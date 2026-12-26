"""Render a local Unicode text corpus into synthetic Surya training blocks."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import unicodedata

from PIL import Image, ImageDraw, ImageFont, features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", type=Path, required=True)
    parser.add_argument("--font", type=Path, action="append", required=True,
                        help="Font with coverage for the corpus script, repeat for variety")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=10000, help="Maximum lines, 0 means all")
    args = parser.parse_args()
    if not features.check_feature("raqm"):
        parser.error("Pillow needs libraqm support to shape Indic scripts correctly.")
    if args.limit < 0:
        parser.error("Limit must be nonnegative.")
    from fontTools.ttLib import TTFont
    fonts = []
    for path in args.font:
        with TTFont(path, fontNumber=0) as font:
            coverage = set(font.getBestCmap())
        fonts.append((path, coverage))
    args.output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    seen = set()
    count = skipped = 0
    with args.text.open(encoding="utf-8") as handle:
        for line in handle:
            text = unicodedata.normalize("NFC", line.strip())
            if not 8 <= len(text) <= 120 or text in seen:
                skipped += 1
                continue
            chars = {ord(c) for c in text if not c.isspace() and unicodedata.category(c) != "Cf"}
            choices = [path for path, coverage in fonts if chars <= coverage]
            if not choices:
                skipped += 1
                continue
            seen.add(text)
            path = rng.choice(choices)
            font = ImageFont.truetype(str(path), rng.randint(22, 36), layout_engine=ImageFont.Layout.RAQM)
            probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
            box = probe.textbbox((0, 0), text, font=font)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            pad = rng.randint(8, 18)
            image = Image.new("RGB", (box[2]-box[0]+2*pad, box[3]-box[1]+2*pad), "white")
            ImageDraw.Draw(image).text((pad-box[0], pad-box[1]), text, font=font, fill="black")
            group = "synthetic_text:" + hashlib.sha256(text.encode()).hexdigest()
            key = hashlib.sha256((str(args.text.resolve()) + group).encode()).hexdigest()
            image.save(args.output / (key + ".png"))
            (args.output / (key + ".json")).write_text(json.dumps({
                "image": key + ".png", "text": text, "document_id": group,
                "source": str(args.text), "reviewed": True, "split": "train",
            }, ensure_ascii=False), encoding="utf-8")
            count += 1
            if args.limit and count >= args.limit:
                break
    print(f"Rendered {count} lines, skipped {skipped}")

if __name__ == "__main__":
    main()
