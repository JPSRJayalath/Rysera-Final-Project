"""
Download Hugging Face datasets for offline use.

Usage:
    python scripts/download_hf_datasets.py

This uses huggingface_hub.snapshot_download to grab dataset repo files into
data/models/hf_datasets/<dataset_id>/ so you can load them later without
an internet connection.

WARNING: Some of these are huge (FineWeb is multiple TB). The script lists
size info where available and lets you pick which ones to download.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from huggingface_hub import snapshot_download, list_repo_files
except ImportError as exc:
    print("huggingface_hub not installed. Run:  pip install huggingface_hub")
    raise

CONFIG_PATH = PROJECT_ROOT / "config" / "datasets.json"
HF_BASE = PROJECT_ROOT / "data" / "models" / "hf_datasets"


# Hugging Face dataset IDs extracted from your config, grouped by category.
# These are the repo IDs (org/dataset-name), not the web URLs.
HF_DATASETS = {
    "text_only": {
        "FineWeb": "HuggingFaceFW/fineweb",
        "IndicCorpV2": "ai4bharat/IndicCorpV2",
        "Sinhala 1.5B Corpus": "sinhala-nlp/sinhala-1.5B-corpus",
    },
    "text_recognition_images": {
        "Tamil Synthetic OCR": "Nevidu/tamil_synthetic_ocr",
        "ICDAR 2019 SROIE": "jsdnrs/ICDAR2019-SROIE",
    },
}


def size_warning(repo_id: str) -> str:
    """Return a human-friendly warning for known-large datasets."""
    large = {
        "HuggingFaceFW/fineweb": "⚠ VERY LARGE (multiple TB). Do NOT download the full repo unless you have TB of free disk. Pick specific files instead.",
        "ai4bharat/IndicCorpV2": "⚠ Large (several GB). Consider downloading only the language(s) you need.",
        "sinhala-nlp/sinhala-1.5B-corpus": "⚠ Large (multiple GB).",
    }
    return large.get(repo_id, "")


def download_hf_dataset(repo_id: str, dest_dir: Path) -> bool:
    """Download an entire HF dataset repo to dest_dir for offline use."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n  Downloading {repo_id} -> {dest_dir}")
    try:
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(dest_dir),
            local_dir_use_symlinks=False,  # copy files, not symlinks (portable offline)
        )
        print(f"  [ok] {repo_id} downloaded.")
        return True
    except Exception as exc:
        print(f"  [fail] {repo_id}: {exc}")
        return False


def download_selected_file(repo_id: str, filename: str, dest_dir: Path) -> bool:
    """Download a single file from an HF dataset repo."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download
    print(f"\n  Downloading {repo_id} -> {filename}")
    try:
        path = hf_hub_download(
            repo_id=repo_id,
            repo_type="dataset",
            filename=filename,
            local_dir=str(dest_dir),
            local_dir_use_symlinks=False,
        )
        print(f"  [ok] saved to {path}")
        return True
    except Exception as exc:
        print(f"  [fail] {repo_id}/{filename}: {exc}")
        return False


def list_files(repo_id: str) -> list[str]:
    """List files in an HF dataset repo (helps you pick specific files)."""
    try:
        return list_repo_files(repo_id, repo_type="dataset")
    except Exception as exc:
        print(f"    (could not list files: {exc})")
        return []


def main() -> None:
    HF_BASE.mkdir(parents=True, exist_ok=True)

    if not CONFIG_PATH.exists():
        print(f"Config not found: {CONFIG_PATH}")
        return

    print("=" * 60)
    print("Hugging Face Offline Dataset Downloader")
    print("=" * 60)
    print("Files will be saved under: data/models/hf_datasets/")
    print("You can load them offline later with the `datasets` library.")
    print()

    # Show what's available
    for cat, datasets in HF_DATASETS.items():
        print(f"\n--- {cat} ---")
        for name, repo_id in datasets.items():
            warn = size_warning(repo_id)
            print(f"  {name}: {repo_id}")
            if warn:
                print(f"      {warn}")

    print("\n" + "=" * 60)
    choice = input("\nDownload ALL listed HF datasets? (y/n/s for specific files): ").strip().lower()

    if choice == "y":
        for cat, datasets in HF_DATASETS.items():
            for name, repo_id in datasets.items():
                dest = HF_BASE / repo_id.replace("/", "__")
                if dest.exists() and any(dest.iterdir()):
                    print(f"\n  [skip] {repo_id} already present.")
                    continue
                download_hf_dataset(repo_id, dest)

    elif choice == "s":
        # Let user pick a repo, then list files and pick one
        print("\nAvailable repos:")
        flat = []
        for cat, datasets in HF_DATASETS.items():
            for name, repo_id in datasets.items():
                flat.append((name, repo_id))
                print(f"  {len(flat)}. {name} ({repo_id})")
        pick = input("Enter repo number: ").strip()
        try:
            idx = int(pick) - 1
            name, repo_id = flat[idx]
        except (ValueError, IndexError):
            print("Invalid selection.")
            return

        files = list_files(repo_id)
        if not files:
            print("No files listed; aborting.")
            return

        print(f"\nFiles in {repo_id} (first 20):")
        for i, f in enumerate(files[:20], 1):
            print(f"  {i}. {f}")
        fpick = input("Enter file number to download: ").strip()
        try:
            fidx = int(fpick) - 1
            filename = files[fidx]
        except (ValueError, IndexError):
            print("Invalid selection.")
            return

        dest = HF_BASE / repo_id.replace("/", "__")
        download_selected_file(repo_id, filename, dest)

    else:
        print("Aborted.")

    print("\n" + "=" * 60)
    print("Done. To load offline later (example):")
    print()
    print("  from datasets import load_from_disk")
    print("  ds = load_from_disk(\"data/models/hf_datasets/HuggingFaceFW__fineweb\")")
    print()
    print("Or with huggingface_hub (offline mode):")
    print("  from huggingface_hub import snapshot_download")
    print("  snapshot_download(repo_id=\"HuggingFaceFW/fineweb\", repo_type=\"dataset\",")
    print("                    local_dir=\"data/models/hf_datasets/HuggingFaceFW__fineweb\")")
    print("=" * 60)


if __name__ == "__main__":
    main()
