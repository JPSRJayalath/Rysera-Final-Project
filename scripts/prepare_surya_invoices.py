"""Prepare annotated synthetic invoice fields as Surya block training examples."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import re

from PIL import Image

TEMPLATE = re.compile(r"^(Template\d+)_Instance\d+$")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=Path("data/raw"))
    parser.add_argument("--labels", type=Path, default=Path("data/ground_truth"))
    parser.add_argument("--output", type=Path, default=Path("data/self_learning/prepared_invoices"))
    parser.add_argument("--limit", type=int, default=200, help="Maximum source documents")
    parser.add_argument("--page-width", type=float, default=595.28)
    parser.add_argument("--page-height", type=float, default=841.89)
    parser.add_argument("--accept-ground-truth", action="store_true",
                        help="Confirm the source annotations are suitable training targets")
    args = parser.parse_args()
    if not args.accept_ground_truth:
        parser.error("Review the source annotations, then pass --accept-ground-truth.")
    if args.limit < 2 or min(args.page_width, args.page_height) <= 0:
        parser.error("Use a limit of at least 2 and positive page dimensions.")

    images = {}
    with os.scandir(args.images) as entries:
        for entry in entries:
            path = Path(entry.path)
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"} and TEMPLATE.fullmatch(path.stem):
                images[path.stem] = path
    candidates = [p for p in args.labels.glob("*.json")
                  if TEMPLATE.fullmatch(p.stem) and p.stem in images]
    random.Random(42).shuffle(candidates)
    args.output.mkdir(parents=True, exist_ok=True)
    documents = blocks = skipped = 0
    for path in candidates:
        if documents >= args.limit:
            break
        try:
            labels = json.loads(path.read_text(encoding="utf-8"))
            with Image.open(images[path.stem]) as source:
                image = source.convert("RGB")
            width, height = image.size
            sx, sy = width / args.page_width, height / args.page_height
            template = TEMPLATE.fullmatch(path.stem).group(1)
            count = 0
            for field, value in labels.items():
                if not isinstance(value, dict):
                    continue
                text, bbox = value.get("text"), value.get("bbox")
                if not isinstance(text, str) or not text.strip():
                    continue
                if not (isinstance(bbox, list) and len(bbox) == 2
                        and all(isinstance(pt, list) and len(pt) == 2 for pt in bbox)):
                    continue
                try:
                    xs = [float(pt[0]) for pt in bbox]
                    ys = [float(pt[1]) for pt in bbox]
                    # Template annotations use PDF coordinates with origin at bottom left.
                    x0 = max(0, int(min(xs) * sx) - 2)
                    x1 = min(width, int(max(xs) * sx) + 3)
                    y0 = max(0, int((args.page_height - max(ys)) * sy) - 2)
                    y1 = min(height, int((args.page_height - min(ys)) * sy) + 3)
                except (TypeError, ValueError, OverflowError):
                    continue
                if x1 <= x0 or y1 <= y0:
                    continue
                key = hashlib.sha256((path.stem + ":" + field).encode()).hexdigest()
                crop = image.crop((x0, y0, x1, y1))
                crop.save(args.output / (key + ".png"))
                meta = {"image": key + ".png", "text": text.strip(),
                        "document_id": template, "source_document": path.stem,
                        "field": field, "reviewed": True, "source": "template_ground_truth"}
                (args.output / (key + ".json")).write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
                count += 1
            if count:
                documents += 1
                blocks += count
        except (OSError, ValueError, TypeError, AttributeError):
            skipped += 1
    print(f"Prepared {blocks} blocks from {documents} documents in {args.output}")
    print(f"Unreadable documents skipped {skipped}. Inspect crops before training.")


if __name__ == "__main__":
    main()
