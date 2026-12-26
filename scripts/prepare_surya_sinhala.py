"""Import labeled Sinhala handwriting into Surya training blocks."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import shutil

from openpyxl import load_workbook


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("New-Data/Sinhala_OCR_Dataset"))
    parser.add_argument("--output", type=Path, default=Path("data/self_learning/sinhala"))
    parser.add_argument("--include-augmented", action="store_true")
    args = parser.parse_args()
    counts = {}
    missing = 0

    def add(image, label, participant, split):
        nonlocal missing
        if not image.is_file() or not str(label or "").strip() or not participant:
            missing += 1
            return
        group = "sinhala:" + str(participant).upper()
        key = hashlib.sha256((split + "\0" + str(image.resolve()) + "\0" + str(label)).encode()).hexdigest()
        dest = args.output / split
        dest.mkdir(parents=True, exist_ok=True)
        name = key + image.suffix.lower()
        if not (dest / name).exists():
            shutil.copy2(image, dest / name)
        (dest / (key + ".json")).write_text(json.dumps({
            "image": name, "text": str(label).strip(), "document_id": group,
            "split": split, "source": "sinhala_handwriting", "reviewed": True,
        }, ensure_ascii=False), encoding="utf-8")
        counts[split] = counts.get(split, 0) + 1

    for folder, split in [("Train_Dataset", "train"), ("Validation_Dataset", "validation"),
                          ("Test_Dataset", "test")]:
        for sheet in sorted((args.source / "Raw" / folder).glob("*/*.xlsx")):
            book = load_workbook(sheet, read_only=True, data_only=True)
            try:
                rows = book.active.values
                headers = [str(v).strip() for v in next(rows)]
                indexes = [headers.index(k) for k in ("Image Path", "Label", "Participant_ID")]
                for row in rows:
                    image, label, participant = (row[i] for i in indexes)
                    if image:
                        add(sheet.parent / str(image), label, participant, split)
            finally:
                book.close()

    if args.include_augmented:
        for sheet in sorted((args.source / "Augmented/Augmented_Train").glob("*/*.csv")):
            with sheet.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    if str(row.get("is_augmented", "")).lower() not in ("true", "1"):
                        continue
                    source = row.get("source_image", "")
                    match = re.search(r"P_\d+", source, re.I)
                    if not match:
                        missing += 1
                        continue
                    add(sheet.parent.parent / row["image_path"], row.get("Label"),
                        match.group().upper(), "train")
    print("Prepared", counts, "Missing or incomplete rows", missing)


if __name__ == "__main__":
    main()
