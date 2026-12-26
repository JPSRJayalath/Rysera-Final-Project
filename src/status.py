"""
Local storage status checker for Rysera.

Checks:
- Python packages (streamlit, opencv, huggingface_hub, datasets, surya_ocr, etc.)
- Downloaded Hugging Face datasets in data/models/hf_datasets/
- Raw dataset files in data/raw/

Returns "installed" or "not detected in local storage" for each item.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
HF_DIR = DATA_DIR / "models" / "hf_datasets"
RAW_DIR = DATA_DIR / "raw"


@dataclass
class StatusItem:
    name: str
    kind: str  # "package" | "hf_dataset" | "raw_dataset"
    installed: bool
    detail: str = ""
    path: Optional[str] = None


def check_package(pkg_name: str) -> StatusItem:
    """Check if a Python package is installed."""
    try:
        ver = version(pkg_name)
        return StatusItem(
            name=pkg_name,
            kind="package",
            installed=True,
            detail=f"v{ver}",
        )
    except PackageNotFoundError:
        return StatusItem(
            name=pkg_name,
            kind="package",
            installed=False,
            detail="not detected in local storage",
        )


def check_hf_dataset(repo_id: str) -> StatusItem:
    """Check if a Hugging Face dataset has been downloaded locally."""
    safe_name = repo_id.replace("/", "__")
    dest = HF_DIR / safe_name
    if dest.exists() and any(dest.iterdir()):
        # Count files
        file_count = sum(1 for _ in dest.rglob("*") if _.is_file())
        return StatusItem(
            name=repo_id,
            kind="hf_dataset",
            installed=True,
            detail=f"{file_count} file(s)",
            path=str(dest),
        )
    return StatusItem(
        name=repo_id,
        kind="hf_dataset",
        installed=False,
        detail="not detected in local storage",
    )


def check_raw_dataset(filename: str) -> StatusItem:
    """Check if a raw dataset file exists locally."""
    path = RAW_DIR / filename
    if path.exists():
        return StatusItem(
            name=filename,
            kind="raw_dataset",
            installed=True,
            detail=f"{path.stat().st_size:,} bytes",
            path=str(path),
        )
    return StatusItem(
        name=filename,
        kind="raw_dataset",
        installed=False,
        detail="not detected in local storage",
    )


# Packages the project expects
EXPECTED_PACKAGES = [
    "streamlit",
    "opencv-python-headless",
    "pandas",
    "openpyxl",
    "Pillow",
    "surya_ocr",
    "huggingface_hub",
    "datasets",
]

# HF datasets referenced in config
REFERENCED_HF_DATASETS = [
    "ai4bharat/IndicCorpV2",
    "sinhala-nlp/sinhala-1.5B-corpus",
    "Nevidu/tamil_synthetic_ocr",
    "jsdnrs/ICDAR2019-SROIE",
]


def get_all_status() -> list[StatusItem]:
    """Return a combined status list for packages, HF datasets, and raw files."""
    results: list[StatusItem] = []

    # Packages
    for pkg in EXPECTED_PACKAGES:
        results.append(check_package(pkg))

    # HF datasets
    HF_DIR.mkdir(parents=True, exist_ok=True)
    for repo in REFERENCED_HF_DATASETS:
        results.append(check_hf_dataset(repo))

    # Raw dataset files (just report the directory status, not individual files)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    raw_files = [p for p in RAW_DIR.iterdir() if p.is_file()]
    if raw_files:
        results.append(
            StatusItem(
                name="data/raw/ (directory)",
                kind="raw_dataset",
                installed=True,
                detail=f"{len(raw_files):,} file(s)",
                path=str(RAW_DIR),
            )
        )
    else:
        results.append(
            StatusItem(
                name="data/raw/ (directory)",
                kind="raw_dataset",
                installed=False,
                detail="not detected in local storage — empty",
                path=str(RAW_DIR),
            )
        )

    return results


def summary() -> dict[str, int]:
    """Count installed vs not detected."""
    items = get_all_status()
    installed = sum(1 for i in items if i.installed)
    not_detected = sum(1 for i in items if not i.installed)
    return {
        "total": len(items),
        "installed": installed,
        "not_detected": not_detected,
    }
