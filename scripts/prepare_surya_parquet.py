"""Import local image/text Parquet shards into Surya training blocks."""
import argparse
import hashlib
import json
from pathlib import Path

from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/self_learning/sinhala_synthetic"))
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="train")
    args = parser.parse_args()
    dataset = load_dataset("parquet", data_files=[str(p) for p in args.input],
                           split="train", streaming=True)
    dest = args.output / args.split
    dest.mkdir(parents=True, exist_ok=True)
    count = skipped = 0
    for row in dataset:
        image = row.get(args.image_column)
        text = row.get(args.text_column)
        if not hasattr(image, "save") or not isinstance(text, str) or not text.strip():
            skipped += 1
            continue
        rgb = image.convert("RGB")
        # Group identical transcriptions together during validation splitting.
        group = "synthetic:" + hashlib.sha256(text.strip().encode()).hexdigest()
        key = hashlib.sha256(rgb.tobytes() + group.encode()).hexdigest()
        name = key + ".png"
        if not (dest / name).exists():
            rgb.save(dest / name)
        (dest / (key + ".json")).write_text(json.dumps({
            "image": name, "text": text.strip(), "document_id": group,
            "split": args.split, "source": "local_parquet", "reviewed": True,
        }, ensure_ascii=False), encoding="utf-8")
        count += 1
    print(f"Imported {count} rows; skipped {skipped}. Output: {dest}")


if __name__ == "__main__":
    main()
