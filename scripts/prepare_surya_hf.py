"""Convert locally stored paired Tamil and SROIE datasets to Surya blocks."""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

ROOT = Path("data/models/hf_datasets")


def save_block(output, image, text, group, source, split="train"):
    if not isinstance(text, str) or not text.strip():
        return
    key = hashlib.sha256((source + "\0" + group + "\0" + text.strip()
                          ).encode("utf-8") + image.tobytes()).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    image_name = key + ".png"
    if not (output / image_name).exists():
        image.convert("RGB").save(output / image_name)
    (output / (key + ".json")).write_text(json.dumps({
        "image": image_name, "text": text.strip(), "document_id": group,
        "source": source, "split": split, "reviewed": True,
    }, ensure_ascii=False), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=Path("data/self_learning/prepared_all"))
    parser.add_argument("--source", choices=["all", "tamil", "sroie", "local-receipts"], default="all")
    parser.add_argument("--accept-ground-truth", action="store_true")
    args = parser.parse_args()
    if not args.accept_ground_truth:
        parser.error("Pass --accept-ground-truth to use the supplied annotations.")
    if args.source in ("all", "tamil"):
        from datasets import Dataset
        paths = sorted((args.root / "Nevidu__tamil_synthetic_ocr/data").glob("*.arrow"))
        if not paths:
            parser.error("Tamil Arrow files were not found.")
        count = 0
        for path in paths:
            for row in Dataset.from_file(str(path)):
                text = row.get("text")
                image = row.get("image")
                if not text or image is None:
                    continue
                group = "tamil:" + hashlib.sha256(text.strip().encode()).hexdigest()
                save_block(args.output / "tamil", image, text, group, "tamil_synthetic")
                count += 1
        print(f"Tamil rows processed {count}")
    if args.source in ("all", "sroie"):
        import pyarrow.parquet as pq
        paths = sorted((args.root / "jsdnrs__ICDAR2019-SROIE/data").glob("*.parquet"))
        if not paths:
            parser.error("SROIE Parquet files were not found.")
        for path in paths:
            split = "test" if path.name.startswith("test") else "train"
            count = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=8):
                for row in batch.to_pylist():
                    raw = row["image"]
                    if not raw or not raw.get("bytes"):
                        continue
                    with Image.open(BytesIO(raw["bytes"])) as src:
                        image = src.convert("RGB")
                    words, boxes = row["words"], row["bboxes"]
                    if len(words) != len(boxes):
                        continue
                    group = "sroie:" + str(row["key"])
                    for word, box in zip(words, boxes):
                        if not word:
                            continue
                        if len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
                            x0, y0, x1, y1 = box
                        else:
                            points = box
                            if not points or not all(isinstance(p, list) and len(p) == 2 for p in points):
                                continue
                            x0, x1 = min(p[0] for p in points), max(p[0] for p in points)
                            y0, y1 = min(p[1] for p in points), max(p[1] for p in points)
                        rect = (max(0, int(x0)-2), max(0, int(y0)-2),
                                min(image.width, int(x1)+3), min(image.height, int(y1)+3))
                        if rect[2] <= rect[0] or rect[3] <= rect[1]:
                            continue
                        save_block(args.output / "sroie", image.crop(rect), word, group, "sroie", split)
                        count += 1
            print(f"{path.name} blocks processed {count}")

    if args.source in ("all", "local-receipts"):
        import pyarrow.parquet as pq
        known = set()
        for path in (args.root / "jsdnrs__ICDAR2019-SROIE/data").glob("*.parquet"):
            for batch in pq.ParquetFile(path).iter_batches(columns=["key"]):
                known.update(row["key"] for row in batch.to_pylist())
        count = 0
        for path in Path("data/ground_truth").glob("X*.json"):
            try:
                row = json.loads(path.read_text(encoding="utf-8"))
                if row.get("key", path.stem) in known or "words" not in row or "bboxes" not in row:
                    continue
                image_path = next((p for p in (
                    Path("data/raw") / (path.stem + ext) for ext in (".jpg", ".png", ".jpeg")
                ) if p.is_file()), None)
                if image_path is None or len(row["words"]) != len(row["bboxes"]):
                    continue
                with Image.open(image_path) as src:
                    image = src.convert("RGB")
                for word, box in zip(row["words"], row["bboxes"]):
                    if not word:
                        continue
                    if len(box) == 4 and all(isinstance(v, (int, float)) for v in box):
                        x0, y0, x1, y1 = box
                    elif box and all(isinstance(p, list) and len(p) == 2 for p in box):
                        x0, x1 = min(p[0] for p in box), max(p[0] for p in box)
                        y0, y1 = min(p[1] for p in box), max(p[1] for p in box)
                    else:
                        continue
                    rect = (max(0, int(x0)-2), max(0, int(y0)-2),
                            min(image.width, int(x1)+3), min(image.height, int(y1)+3))
                    if rect[2] > rect[0] and rect[3] > rect[1]:
                        save_block(args.output / "local_receipts", image.crop(rect), word,
                                   "local_receipt:" + path.stem, "local_receipts")
                        count += 1
            except (OSError, ValueError, TypeError):
                continue
        print(f"Additional local receipt blocks processed {count}")


if __name__ == "__main__":
    main()
