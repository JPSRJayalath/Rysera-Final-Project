"""
Check local storage status for Rysera.

Usage:
    python scripts/check_status.py

Shows which Python packages and datasets are installed locally,
and which are "not detected in local storage".
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.status import get_all_status, summary


def main() -> None:
    items = get_all_status()
    sums = summary()

    print("=" * 70)
    print("Rysera — Local Storage Status")
    print("=" * 70)
    print()

    # Group by kind
    packages = [i for i in items if i.kind == "package"]
    hf = [i for i in items if i.kind == "hf_dataset"]
    raw = [i for i in items if i.kind == "raw_dataset"]

    def print_section(title: str, section_items: list) -> None:
        print(f"--- {title} ---")
        if not section_items:
            print("  (none)")
        for it in section_items:
            mark = "✓" if it.installed else "✗"
            state = "installed" if it.installed else "NOT DETECTED IN LOCAL STORAGE"
            line = f"  {mark} {it.name}"
            if it.detail:
                line += f" — {it.detail}"
            print(line)
            if it.path:
                print(f"      path: {it.path}")
        print()

    print_section("Python Packages", packages)
    print_section("Hugging Face Datasets (offline)", hf)
    print_section("Raw Dataset Files", raw)

    print("=" * 70)
    print(f"Total: {sums['total']}  |  Installed: {sums['installed']}  |  "
          f"Not detected: {sums['not_detected']}")
    print("=" * 70)

    if sums["not_detected"] > 0:
        print("\nTip: Run 'python scripts/download_hf_datasets.py' to download "
              "missing HF datasets, or place files in data/raw/ for raw datasets.")
    else:
        print("\nEverything is detected in local storage.")


if __name__ == "__main__":
    main()
