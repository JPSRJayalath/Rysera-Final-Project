"""Import local image/text Parquet shards into Surya training blocks."""
import argparse
import hashlib
import json
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq


def decode_image(image, parquet_paths):
    """Decode a datasets Image, Parquet image struct, or referenced local path."""
    from PIL import Image

    if hasattr(image, "convert"):
        return image.convert("RGB")

    image_bytes = None
    image_path = None
    if isinstance(image, dict):
        image_bytes = image.get("bytes")
        image_path = image.get("path")
    elif isinstance(image, (bytes, bytearray)):
        image_bytes = image
    elif isinstance(image, (str, Path)):
        image_path = image

    if isinstance(image_bytes, (bytes, bytearray)) and image_bytes:
        try:
            with Image.open(BytesIO(image_bytes)) as source:
                return source.convert("RGB")
        except (OSError, ValueError):
            return None

    if isinstance(image_path, (str, Path)) and image_path:
        candidate = Path(image_path)
        paths = [candidate] if candidate.is_absolute() else [
            candidate,
            *(parquet_path.parent / candidate for parquet_path in parquet_paths),
        ]
        for path in paths:
            try:
                resolved = path.resolve(strict=True)
                within_input = False
                for parquet_path in parquet_paths:
                    try:
                        resolved.relative_to(parquet_path.parent.resolve())
                        within_input = True
                        break
                    except ValueError:
                        continue
                if not within_input:
                    continue
                if not resolved.is_file():
                    continue
                with Image.open(resolved) as source:
                    return source.convert("RGB")
            except (OSError, ValueError):
                continue
    return None


def iter_parquet_rows(parquet_path, image_column, text_column):
    """Read required columns in batches without merging unrelated schemas."""
    parquet_file = pq.ParquetFile(parquet_path)
    required_columns = [image_column, text_column]
    missing_columns = [column for column in required_columns if column not in parquet_file.schema_arrow.names]
    if missing_columns:
        raise ValueError(
            f"{parquet_path} is missing required column(s): {', '.join(missing_columns)}"
        )

    for batch in parquet_file.iter_batches(columns=required_columns, batch_size=32):
        yield from batch.to_pylist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/self_learning/sinhala_synthetic"))
    parser.add_argument("--image-column", default="image")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--split", choices=["train", "validation", "test"], default="train")
    args = parser.parse_args()
    dest = args.output / args.split
    dest.mkdir(parents=True, exist_ok=True)
    count = skipped = 0
    for parquet_path in args.input:
        total_rows = pq.ParquetFile(parquet_path).metadata.num_rows
        processed = 0
        imported_before = count
        skipped_before = skipped
        report_interval = max(1, total_rows // 20)
        print(f"Processing {parquet_path.name}: {total_rows} rows", flush=True)
        for row in iter_parquet_rows(parquet_path, args.image_column, args.text_column):
            processed += 1
            image = decode_image(row.get(args.image_column), args.input)
            text = row.get(args.text_column)
            if image is None or not isinstance(text, str) or not text.strip():
                skipped += 1
            else:
                # Group identical transcriptions together during validation splitting.
                group = "synthetic:" + hashlib.sha256(text.strip().encode()).hexdigest()
                key = hashlib.sha256(image.tobytes() + group.encode()).hexdigest()
                name = key + ".png"
                if not (dest / name).exists():
                    image.save(dest / name)
                (dest / (key + ".json")).write_text(json.dumps({
                    "image": name, "text": text.strip(), "document_id": group,
                    "split": args.split, "source": "local_parquet", "reviewed": True,
                }, ensure_ascii=False), encoding="utf-8")
                count += 1
            if processed == total_rows or processed % report_interval == 0:
                imported = count - imported_before
                skipped_file = skipped - skipped_before
                print(
                    f"{parquet_path.name}: {processed}/{total_rows} rows "
                    f"(imported {imported}, skipped {skipped_file})",
                    flush=True,
                )
    print(f"Imported {count} rows; skipped {skipped}. Output: {dest}", flush=True)


if __name__ == "__main__":
    main()
