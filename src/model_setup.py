"""Prepare model files for local OCR, training and invoice extraction."""
from __future__ import annotations

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.model_catalog import INVOICE_MODELS, discover_invoice_models, gguf_quantization

ROOT = Path(__file__).resolve().parents[1]
STATE = ROOT / "data" / "models" / ".model_setup.json"
SURYA_BASE = "datalab-to/surya-ocr-2.5"
SURYA_GGUF = "datalab-to/surya-ocr-2.5-gguf"
SURYA_FILES = ("surya-2.5.gguf", "surya-2.5-mmproj.gguf")


def _invoice_download(model, cached):
    if model in cached and cached[model].is_file():
        return str(cached[model])
    from huggingface_hub import HfApi, hf_hub_download

    repo, quant = model.rsplit(":", 1)
    files = HfApi().list_repo_files(repo)
    matches = [f for f in files if gguf_quantization(f) == quant.upper()
               and "mmproj" not in f.lower()]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one {quant} GGUF file in {repo}, found {len(matches)}.")
    return hf_hub_download(repo, matches[0])


def _surya_file(filename):
    from huggingface_hub import hf_hub_download

    try:
        return hf_hub_download(SURYA_GGUF, filename, local_files_only=True)
    except Exception:
        return hf_hub_download(SURYA_GGUF, filename)


def _training_model(previous):
    from huggingface_hub import snapshot_download

    if previous:
        path = Path(previous)
        if (path / "config.json").is_file() and any(path.glob("*.safetensors")):
            return str(path)
    return snapshot_download(SURYA_BASE)


def prepare_models():
    """Download missing files in parallel. Failed downloads retry next launch."""
    try:
        previous = json.loads(STATE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        previous = {}
    if not isinstance(previous, dict):
        previous = {}
    _, cached = discover_invoice_models()
    jobs = {
        "Surya training checkpoint": lambda: _training_model(previous.get(SURYA_BASE)),
        **{filename: (lambda f=filename: _surya_file(f)) for filename in SURYA_FILES},
        **{model: (lambda m=model: _invoice_download(m, cached)) for model, _ in INVOICE_MODELS},
    }
    completed = {}
    errors = []
    print("[Rysera setup] Checking local model files. First downloads may take a while.", flush=True)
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
                print(f"[Rysera setup] Ready: {name}", flush=True)
            except Exception as exc:
                errors.append(name)
                print(f"[Rysera setup] Could not prepare {name}: {exc}", flush=True)
    if SURYA_BASE not in completed and "Surya training checkpoint" in completed:
        completed[SURYA_BASE] = completed.pop("Surya training checkpoint")
    try:
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(completed, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"[Rysera setup] Could not save setup state: {exc}", flush=True)
    if all(name in completed for name in SURYA_FILES):
        os.environ.setdefault("SURYA_GGUF_LOCAL_MODEL_PATH", completed[SURYA_FILES[0]])
        os.environ.setdefault("SURYA_GGUF_LOCAL_MMPROJ_PATH", completed[SURYA_FILES[1]])
    if SURYA_BASE in completed:
        os.environ.setdefault("RYSERA_SURYA_BASE_MODEL", completed[SURYA_BASE])
    if errors:
        print("[Rysera setup] Some downloads failed. They will be retried on the next launch.", flush=True)
    else:
        print("[Rysera setup] All model files are ready.", flush=True)
