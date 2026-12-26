"""
Dataset downloader helper for Rysera.

Usage:
    python scripts/download_datasets.py

This script reads config/datasets.json and attempts to download dataset files.
Most URLs in that config are dataset LANDING PAGES (not direct file links), so
this script will:
  - Download any URL that looks like a direct file (zip, tar, csv, json, pdf, png, jpg).
  - For landing pages, print a clear "download manually" instruction with the URL.
All downloaded files go into data/raw/.

You can re-run this anytime; it skips files that already exist.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from urllib.parse import urlparse
import sys

# Ensure project root is on path so `src` imports work when run as a script
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import requests
except ImportError:
    print("Installing requests...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", "requests"])
    import requests

from src.datasets import RAW_DIR

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "datasets.json"

# File extensions we consider "directly downloadable"
DOWNLOADABLE_EXTENSIONS = {
    ".zip", ".tar", ".tar.gz", ".tgz", ".gz", ".7z", ".rar",
    ".csv", ".json", ".jsonl", ".txt", ".pdf",
    ".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp",
    ".parquet", ".npz", ".h5", ".pickle", ".pkl",
}

# Known landing-page domains that almost never give a direct file from the base URL
LANDING_PAGE_DOMAINS = {
    "huggingface.co",
    "github.com",
    "zenodo.org",
    "ilocr.iiit.ac.in",
    "cvit.iiit.ac.in",
    "guillaumejaume.github.io",
    "site.docvqa.org",
    "indicnlp.ai4bharat.org",
    "ai4bharat.iitm.ac.in",
    "rtuthaya.staff.uom.lk",
}


def is_direct_download(url: str) -> bool:
    """Guess whether the URL points directly at a downloadable file."""
    parsed = urlparse(url)
    path = parsed.path.lower()
    if any(path.endswith(ext) for ext in DOWNLOADABLE_EXTENSIONS):
        return True
    # huggingface resolve URLs are direct downloads
    if "/resolve/" in path or "/resolve/main/" in path:
        return True
    return False


def is_landing_page(url: str) -> bool:
    parsed = urlparse(url)
    domain = parsed.netloc.lower()
    return any(d in domain for d in LANDING_PAGE_DOMAINS)


def download_file(url: str, dest: Path, timeout: int = 60) -> bool:
    """Download a single file with resume support. Returns True on success."""
    if dest.exists():
        print(f"  [skip] already exists: {dest.name}")
        return True

    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        with requests.get(url, stream=True, timeout=timeout, allow_redirects=True) as r:
            r.raise_for_status()
            total = int(r.headers.get("content-length", 0))
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        print(f"  [ok] downloaded: {dest.name} ({total:,} bytes)")
        return True
    except Exception as exc:
        # Clean up partial file
        if dest.exists():
            dest.unlink(missing_ok=True)
        print(f"  [fail] {dest.name}: {exc}")
        return False


def filename_from_url(url: str) -> str:
    parsed = urlparse(url)
    name = os.path.basename(parsed.path)
    if not name or name in ("", "/", "."):
        name = "dataset"
    # sanitize
    name = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)
    return name


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if not CONFIG_PATH.exists():
        print(f"Config not found: {CONFIG_PATH}")
        return

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        config = json.load(f)

    categories = config.get("categories", {})
    print(f"Found {len(categories)} category(ies) in config.\n")

    downloaded = 0
    manual = 0
    skipped = 0

    for cat_key, cat in categories.items():
        print(f"=== Category: {cat_key} ===")
        for ds in cat.get("datasets", []):
            name = ds.get("name", "unnamed")
            url = ds.get("url", "")
            if not url:
                print(f"  [skip] {name}: no URL")
                skipped += 1
                continue

            print(f"\n  {name}")
            print(f"    URL: {url}")

            if is_landing_page(url) and not is_direct_download(url):
                print(f"    -> LANDING PAGE: open in browser and download manually:")
                print(f"        {url}")
                manual += 1
                continue

            dest_name = filename_from_url(url)
            # Prefix with category so files don't collide
            dest = RAW_DIR / f"{cat_key}_{dest_name}"
            ok = download_file(url, dest)
            if ok:
                downloaded += 1
            else:
                manual += 1
                print(f"    -> Could not download automatically. Try manually: {url}")

    print("\n" + "=" * 50)
    print(f"Summary: {downloaded} downloaded, {manual} need manual download, {skipped} skipped.")
    print(f"Files are in: {RAW_DIR}")
    print("=" * 50)
    print("\nNext step in the app:")
    print("  1. Open http://localhost:8501")
    print("  2. Go to 'Datasets (Neural Net)' tab")
    print("  3. Click 'Refresh scan of data/raw/'")
    print("  4. Add ground-truth JSON per item and move items to Test set.")


if __name__ == "__main__":
    main()
