"""Prepare model files inside the project's models directory."""
from __future__ import annotations

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.model_catalog import (
    INVOICE_DIRS, MODELS_DIR, discover_cached_invoice_models,
    discover_invoice_models, gguf_quantization,
)

STATE = MODELS_DIR / ".model_setup.json"
OLD_STATE = MODELS_DIR.parent / "data" / "models" / ".model_setup.json"
SURYA_BASE = "datalab-to/surya-ocr-2.5"
SURYA_GGUF = "datalab-to/surya-ocr-2.5-gguf"
SURYA_FILES = ("surya-2.5.gguf", "surya-2.5-mmproj.gguf")


def _copy_file(source, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if Path(source).resolve() != destination.resolve():
        partial = destination.with_name(destination.name + ".partial")
        shutil.copy2(source, partial)
        partial.replace(destination)
    return str(destination)


def _invoice_download(model, cached, local):
    if model in local and local[model].is_file():
        return str(local[model])
    folder = MODELS_DIR / INVOICE_DIRS[model]
    destination = folder / "model.gguf"
    if model in cached and cached[model].is_file():
        return _copy_file(cached[model], destination)
    from huggingface_hub import HfApi, hf_hub_download

    repo, quant = model.rsplit(":", 1)
    files = HfApi().list_repo_files(repo)
    matches = [f for f in files if gguf_quantization(f) == quant.upper()
               and "mmproj" not in f.lower()]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {quant} GGUF file in {repo}, found {len(matches)}.")
    downloaded = Path(hf_hub_download(repo, matches[0], local_dir=folder))
    if downloaded != destination:
        downloaded.replace(destination)
    return str(destination)


def _surya_file(filename):
    destination = MODELS_DIR / "surya-ocr" / filename
    if destination.is_file():
        return str(destination)
    from huggingface_hub import hf_hub_download

    try:
        cached = hf_hub_download(SURYA_GGUF, filename, local_files_only=True)
    except Exception:
        cached = None
    if cached:
        return _copy_file(cached, destination)
    return hf_hub_download(SURYA_GGUF, filename, local_dir=destination.parent)


def _is_training_checkpoint(path):
    if not (path / "config.json").is_file() or not (path / "tokenizer_config.json").is_file():
        return False
    index = path / "model.safetensors.index.json"
    if index.is_file():
        try:
            shards = set(json.loads(index.read_text(encoding="utf-8"))["weight_map"].values())
            return bool(shards) and all((path / shard).is_file() for shard in shards)
        except (OSError, ValueError, KeyError, TypeError):
            return False
    return (path / "model.safetensors").is_file()


def _training_model(previous):
    destination = MODELS_DIR / "surya-training"
    pending = destination / ".rysera-setup-pending"
    if not pending.exists() and _is_training_checkpoint(destination):
        return str(destination)
    destination.mkdir(parents=True, exist_ok=True)
    pending.touch()
    if previous and _is_training_checkpoint(Path(previous)):
        shutil.copytree(previous, destination, dirs_exist_ok=True, symlinks=False)
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(SURYA_BASE, local_dir=destination)
    pending.unlink()
    return str(destination)


def prepare_models():
    """Reuse project files, migrate known cached files, and download missing ones."""
    previous = {}
    for state in (OLD_STATE, STATE):
        try:
            data = json.loads(state.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                previous.update(data)
        except (OSError, ValueError):
            pass
    _, cached = discover_cached_invoice_models()
    _, local = discover_invoice_models()
    jobs = {
        "Surya training checkpoint": lambda: _training_model(previous.get(SURYA_BASE)),
        **{filename: (lambda f=filename: _surya_file(f)) for filename in SURYA_FILES},
        **{model: (lambda m=model: _invoice_download(m, cached, local)) for model in INVOICE_DIRS},
    }
    completed = {}
    errors = []
    print(f"[Rysera setup] Models directory: {MODELS_DIR}", flush=True)
    for executable in ("llama", "llama-server"):
        if not shutil.which(executable):
            print(f"[Rysera setup] {executable} was not found on PATH. Install llama.cpp "
                  "for local inference.", flush=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = {pool.submit(job): name for name, job in jobs.items()}
        for future in as_completed(futures):
            name = futures[future]
            try:
                completed[name] = future.result()
                print(f"[Rysera setup] Ready: {name} at {completed[name]}", flush=True)
            except Exception as exc:
                errors.append(name)
                print(f"[Rysera setup] Could not prepare {name}: {exc}", flush=True)
    if "Surya training checkpoint" in completed:
        completed[SURYA_BASE] = completed.pop("Surya training checkpoint")
    try:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(completed, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"[Rysera setup] Could not save setup state: {exc}", flush=True)
    os.environ["SURYA_GGUF_LOCAL_MODEL_PATH"] = str(MODELS_DIR / "surya-ocr" / SURYA_FILES[0])
    os.environ["SURYA_GGUF_LOCAL_MMPROJ_PATH"] = str(MODELS_DIR / "surya-ocr" / SURYA_FILES[1])
    os.environ["RYSERA_SURYA_BASE_MODEL"] = str(MODELS_DIR / "surya-training")
    if errors:
        print("[Rysera setup] Some downloads failed. They will be retried on the next launch.", flush=True)
    else:
        print("[Rysera setup] All model files are ready.", flush=True)
