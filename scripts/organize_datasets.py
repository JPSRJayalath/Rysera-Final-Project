"""
Organize datasets added to data/raw/ into the correct project locations.

Scans data/raw/ recursively and:
- Copies supported image files (.jpg, .jpeg, .png) to data/raw/ (flattened top-level)
- Copies ground-truth/annotation JSON/TXT files to data/ground_truth/
- Extracts archives (.zip, .tar) into data/raw/ and re-scans
- Registers everything with the dataset manager

Usage:
    python scripts/organize_datasets.py
"""

from __future__ import annotations

import json
import shutil
import tarfile
import zipfile
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import (
    RAW_DIR, PROCESSED_DIR, TEST_DIR, GROUND_TRUTH_DIR,
    DATA_ROOT, SUPPORTED_EXTENSIONS, dataset_manager,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
ANNOTATION_EXTENSIONS = {".json", ".txt", ".csv"}
ARCHIVE_EXTENSIONS = {".zip", ".tar", ".tar.gz", ".tgz"}


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, TEST_DIR, GROUND_TRUTH_DIR):
        d.mkdir(parents=True, exist_ok=True)


def unique_dest(dest_dir: Path, filename: str) -> Path:
    """Return a non-colliding destination path."""
    dest = dest_dir / filename
    if not dest.exists():
        return dest
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    i = 1
    while True:
        cand = dest_dir / f"{stem}_{i}{suffix}"
        if not cand.exists():
            return cand
        i += 1


def extract_archive(archive_path: Path, extract_to: Path) -> None:
    """Extract a zip or tar archive into extract_to."""
    extract_to.mkdir(parents=True, exist_ok=True)
    name = archive_path.name.lower()
    try:
        if name.endswith(".zip"):
            with zipfile.ZipFile(archive_path, "r") as zf:
                zf.extractall(extract_to)
            print(f"  [extracted ZIP] {archive_path.name} -> {extract_to}")
        elif name.endswith((".tar", ".tar.gz", ".tgz")):
            with tarfile.open(archive_path, "r:*") as tf:
                tf.extractall(extract_to)
            print(f"  [extracted TAR] {archive_path.name} -> {extract_to}")
    except Exception as exc:
        print(f"  [fail] could not extract {archive_path.name}: {exc}")


def collect_files(root: Path) -> dict[str, list[Path]]:
    """Recursively collect files by category."""
    found = {"images": [], "annotations": [], "archives": [], "other": []}
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if path.name == ".DS_Store":
            continue
        ext = path.suffix.lower()
        if ext in IMAGE_EXTENSIONS:
            found["images"].append(path)
        elif ext in ANNOTATION_EXTENSIONS:
            found["annotations"].append(path)
        elif ext in ARCHIVE_EXTENSIONS:
            found["archives"].append(path)
        else:
            found["other"].append(path)
    return found


def main() -> None:
    ensure_dirs()

    if not RAW_DIR.exists():
        print(f"data/raw/ does not exist: {RAW_DIR}")
        return

    print(f"Scanning {RAW_DIR} recursively...\n")
    found = collect_files(RAW_DIR)

    print("=== Summary of files found ===")
    for cat, paths in found.items():
        print(f"  {cat}: {len(paths)}")
    print()

    # 1. Extract archives first
    for arch in found["archives"]:
        extract_dir = RAW_DIR / f"extracted_{arch.stem}"
        extract_archive(arch, extract_dir)

    # Re-collect after extraction
    found = collect_files(RAW_DIR)

    # 2. Copy images to data/raw/ (flattened top-level)
    print("\n=== Copying images to data/raw/ ===")
    img_count = 0
    for img in found["images"]:
        # Skip images already at top level of data/raw/
        if img.parent == RAW_DIR:
            continue
        dest = unique_dest(RAW_DIR, img.name)
        try:
            shutil.copy2(img, dest)
            img_count += 1
            print(f"  [copy] {img.name} -> data/raw/")
        except Exception as exc:
            print(f"  [fail] {img.name}: {exc}")

    # 3. Copy annotations to data/ground_truth/
    print("\n=== Copying annotations to data/ground_truth/ ===")
    gt_count = 0
    for ann in found["annotations"]:
        if ann.parent == GROUND_TRUTH_DIR:
            continue
        dest = unique_dest(GROUND_TRUTH_DIR, ann.name)
        try:
            shutil.copy2(ann, dest)
            gt_count += 1
            print(f"  [copy] {ann.name} -> data/ground_truth/")
        except Exception as exc:
            print(f"  [fail] {ann.name}: {exc}")

    # 4. Re-scan raw directory with dataset manager
    print("\n=== Registering with dataset manager ===")
    new_ids = dataset_manager.scan_raw()
    print(f"  Registered {len(new_ids)} new dataset item(s).")

    print("\n" + "=" * 50)
    print(f"Done! Copied {img_count} image(s) and {gt_count} annotation file(s).")
    print(f"Total items in dataset index: {len(dataset_manager.items)}")
    print("=" * 50)
    print("\nNext step in the app:")
    print("  1. Open http://localhost:8501")
    print("  2. Go to 'Datasets (Neural Net)' tab")
    print("  3. You should see all registered items")
    print("  4. Add ground-truth JSON per item and move items to Test set")


if __name__ == "__main__":
    main()
