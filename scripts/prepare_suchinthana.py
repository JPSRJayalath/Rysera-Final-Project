"""Prepare local Suchinthana Sinhala images and CSV for Surya training."""
import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import unicodedata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/self_learning/sinhala_suchinthana"))
    args = parser.parse_args()
    sheets = list(args.source.glob("*.csv"))
    if len(sheets) != 1:
        parser.error("Expected one CSV in the source folder.")
    counts = {"train": 0, "validation": 0, "test": 0}
    missing = 0
    with sheets[0].open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not {"Filename", "Text"} <= set(reader.fieldnames or []):
            parser.error("CSV must contain Filename and Text columns.")
        print(f"Processing {sheets[0].name}", flush=True)
        for row_number, row in enumerate(reader, 1):
            if row_number % 100 == 0:
                print(f"Processed {row_number} CSV rows", flush=True)
            name = row["Filename"].strip()
            relative_name = PurePosixPath(name.replace("\\", "/"))
            windows_name = PureWindowsPath(name)
            if (relative_name.is_absolute() or windows_name.is_absolute() or windows_name.drive
                    or any(part == ".." for part in relative_name.parts)):
                missing += 1
                continue
            output_dir = args.source / "out"
            image = output_dir.joinpath(*relative_name.parts)
            try:
                image.resolve(strict=True).relative_to(output_dir.resolve())
            except (OSError, ValueError):
                missing += 1
                continue
            text = unicodedata.normalize("NFC", row["Text"].strip())
            if not image.is_file() or not text:
                missing += 1
                continue
            group = hashlib.sha256(text.encode()).hexdigest()
            bucket = int(group[:8], 16) % 100
            split = "train" if bucket < 80 else "validation" if bucket < 90 else "test"
            key = hashlib.sha256(image.read_bytes() + group.encode()).hexdigest()
            dest = args.output / split
            dest.mkdir(parents=True, exist_ok=True)
            image_name = key + image.suffix.lower()
            if not (dest / image_name).exists():
                shutil.copy2(image, dest / image_name)
            (dest / (key + ".json")).write_text(json.dumps({
                "image": image_name, "text": text, "document_id": "suchinthana:" + group,
                "split": split, "source": "Suchinthana/Sinhala_OCR_Dataset_Synthetic",
                "reviewed": True,
            }, ensure_ascii=False), encoding="utf-8")
            counts[split] += 1
    print("Prepared", counts, "Missing images or empty labels", missing, flush=True)


if __name__ == "__main__":
    main()
