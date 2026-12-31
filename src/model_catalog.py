"""Discover invoice models in the project models directory."""
from __future__ import annotations

import re
from pathlib import Path

INVOICE_MODELS = (
    ("unsloth/Qwen3-4B-Instruct-2507-GGUF:UD-Q4_K_XL", "Qwen3 4B Instruct · UD-Q4_K_XL"),
    ("ggml-org/gemma-4-E2B-GGUF:Q8_0", "Gemma 4 E2B · Q8_0"),
    ("ggml-org/gemma-3-4b-it-GGUF:Q4_K_M", "Gemma 3 4B · Q4_K_M"),
)
DEFAULT_INVOICE_MODEL = INVOICE_MODELS[0][0]
MODELS_DIR = Path(__file__).resolve().parents[1] / "models"
INVOICE_DIRS = dict(zip((key for key, _ in INVOICE_MODELS), ("qwen3", "gemma4", "gemma3")))


def gguf_quantization(filename):
    match = re.search(r"(UD[-_]Q\w+|Q\d(?:_\w+)+|BF16|F16)\.gguf$", filename, re.I)
    return match.group(1).upper().replace("UD_", "UD-") if match else None


def discover_cached_invoice_models():
    """Return labels and local paths for cached instruction GGUFs."""
    labels = dict(INVOICE_MODELS)
    paths = {}
    try:
        from huggingface_hub import scan_cache_dir

        cache = scan_cache_dir()
    except (ImportError, OSError, ValueError):
        return labels, paths
    for repo in sorted(cache.repos, key=lambda r: r.repo_id):
        if repo.repo_type != "model":
            continue
        known = [key for key in labels if key.rsplit(":", 1)[0] == repo.repo_id]
        if not known and not re.search(r"(?i)(instruct|chat|qwen.*gguf|gemma.*gguf)", repo.repo_id):
            continue
        for revision in sorted(repo.revisions, key=lambda r: r.last_modified, reverse=True):
            for file in sorted(revision.files, key=lambda f: f.file_name):
                name = file.file_name
                if not name.lower().endswith(".gguf") or "mmproj" in name.lower():
                    continue
                # Only list complete single-file models.
                if re.search(r"-\d{5}-of-\d{5}\.gguf$", name, re.I):
                    continue
                quant = gguf_quantization(name)
                if not quant:
                    continue
                key = repo.repo_id + ":" + quant
                if key not in labels:
                    if known:
                        continue
                    labels[key] = repo.repo_id + " · " + quant
                paths.setdefault(key, Path(file.file_path))
    return labels, paths


def discover_invoice_models():
    """List project GGUF files, retaining the configured names for known models."""
    labels = dict(INVOICE_MODELS)
    paths = {}
    if not MODELS_DIR.is_dir():
        return labels, paths
    for model, folder in INVOICE_DIRS.items():
        path = MODELS_DIR / folder / "model.gguf"
        if not path.is_file():
            candidates = sorted((MODELS_DIR / folder).glob("*.gguf"))
            candidates = [p for p in candidates if "mmproj" not in p.name.lower()]
            if len(candidates) == 1:
                path = candidates[0]
        if path.is_file():
            paths[model] = path
    for path in sorted(MODELS_DIR.rglob("*.gguf")):
        relative = path.relative_to(MODELS_DIR)
        if (relative.parts[0] in {"surya-ocr", "surya-training", *INVOICE_DIRS.values()}
                or any(part.startswith(".") for part in relative.parts)
                or "mmproj" in path.name.lower()
                or re.search(r"-\d{5}-of-\d{5}\.gguf$", path.name, re.I)):
            continue
        key = "local:" + relative.as_posix()
        labels[key] = relative.as_posix()
        paths[key] = path
    return labels, paths
