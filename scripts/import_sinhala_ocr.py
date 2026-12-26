"""Import paired Sinhala OCR images and transcriptions into a separate dataset.

Accepts CSV or XLSX label sheets. Run with --help for column options.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import re
import shutil
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
MANIFEST_FIELDS = ["image", "text", "split", "source"]


def read_sheet(path: Path, sheet: str | None) -> tuple[list[str], list[dict]]:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            return list(reader.fieldnames or []), list(reader)
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook

        book = load_workbook(path, read_only=True, data_only=True)
        try:
            tab = book[sheet] if sheet else book.active
            rows = tab.iter_rows(values_only=True)
            headers = [str(value).strip() if value is not None else "" for value in next(rows, ())]
            return headers, [dict(zip(headers, row)) for row in rows]
        finally:
            book.close()
    raise ValueError("Labels must be a CSV or XLSX file.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path, help="CSV or XLSX label sheet")
    parser.add_argument("--inspect", action="store_true", help="Print column names and exit")
    parser.add_argument("--sheet", help="XLSX sheet name, defaults to the active sheet")
    parser.add_argument("--name", help="Dataset name, using letters, numbers, _ or -")
    parser.add_argument("--images-root", type=Path, help="Folder containing the image paths in the sheet")
    parser.add_argument("--image-column", help="Column containing image paths")
    parser.add_argument("--text-column", help="Column containing verified Unicode transcriptions")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="train")
    parser.add_argument("--source", help="Dataset attribution or source URL")
    args = parser.parse_args()
    try:
        headers, rows = read_sheet(args.labels, args.sheet)
        if args.inspect:
            print("Columns:", ", ".join(headers))
            print("Rows:", len(rows))
            return
        if not args.name or not re.fullmatch(r"[A-Za-z0-9_-]+", args.name):
            raise ValueError("Provide a dataset --name using letters, numbers, _ or -.")
        if args.image_column not in headers or args.text_column not in headers:
            raise ValueError(f"Choose --image-column and --text-column from {headers}.")
        if not args.source:
            raise ValueError("Provide --source with the dataset attribution or URL.")

        dest = ROOT / "data/ocr_datasets" / args.name
        manifest = dest / "manifest.csv"
        existing = {}
        if manifest.exists():
            with manifest.open(encoding="utf-8", newline="") as handle:
                existing = {row["image"]: row for row in csv.DictReader(handle)}
        image_root = args.images_root or args.labels.parent
        pending = {}
        for number, row in enumerate(rows, start=2):
            raw_path, raw_text = row.get(args.image_column), row.get(args.text_column)
            if raw_path is None and raw_text is None:
                continue
            if not str(raw_path or "").strip() or not str(raw_text or "").strip():
                raise ValueError(f"Row {number} has an empty image path or transcription.")
            image = image_root / str(raw_path).strip()
            if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
                raise ValueError(f"Row {number}: image not found or unsupported: {image}")
            digest = hashlib.sha256(image.read_bytes()).hexdigest()
            relative = f"images/{digest}{image.suffix.lower()}"
            text = unicodedata.normalize("NFC", str(raw_text).strip())
            record = {"image": relative, "text": text, "split": args.split, "source": args.source}
            prior = existing.get(relative) or pending.get(relative, (None, None))[0]
            if prior and (prior["text"] != text or prior["split"] != args.split):
                raise ValueError(f"Row {number}: duplicate image has a different label or split.")
            if not prior:
                pending[relative] = (record, image)

        if not pending:
            print("No new image and text pairs to import.")
            return
        (dest / "images").mkdir(parents=True, exist_ok=True)
        for relative, (record, image) in pending.items():
            target = dest / relative
            if not target.exists():
                shutil.copy2(image, target)
            existing[relative] = record
        temp = manifest.with_suffix(".csv.tmp")
        with temp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
            writer.writeheader()
            writer.writerows(existing.values())
        temp.replace(manifest)
        print(f"Imported {len(pending)} pairs into {manifest}")
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"Import failed: {exc}\n")


if __name__ == "__main__":
    main()
