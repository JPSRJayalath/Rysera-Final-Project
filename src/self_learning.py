"""Reviewed OCR feedback, correction learning and training sample storage."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent / "data" / "self_learning"
RULES = ROOT / "corrections.json"
BLOCKS = ROOT / "blocks"


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)


def save_training_pair(session_id, image_path, original_ocr_text, corrected_fields,
                       original_fields=None, language="en", handwriting=False):
    """Save a reviewed field example. The caller must obtain explicit review."""
    key = hashlib.sha256(original_ocr_text.encode("utf-8")).hexdigest()
    _write_json(ROOT / "reviewed" / (key + ".json"), {
        "session_id": session_id, "document_id": key, "image_path": str(image_path),
        "original_ocr_text": original_ocr_text, "original_fields": original_fields or {},
        "corrected_fields": corrected_fields, "language": language,
        "handwriting": handwriting, "reviewed": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
    })
    return key


def save_reviewed_block(image, bbox, text, language, handwriting):
    """Save a manually transcribed OCR block and its source crop."""
    x0, y0, x1, y1 = map(int, bbox)
    h, w = image.shape[:2]
    box = (max(0, x0), max(0, y0), min(w, x1), min(h, y1))
    if box[2] <= box[0] or box[3] <= box[1] or not text.strip():
        raise ValueError("A valid crop and transcription are required.")
    import cv2
    crop = image[box[1]:box[3], box[0]:box[2]]
    if crop.ndim == 3:
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(crop)
    key = hashlib.sha256(pil.tobytes() + str(pil.size).encode()).hexdigest()
    BLOCKS.mkdir(parents=True, exist_ok=True)
    pil.save(BLOCKS / (key + ".png"))
    _write_json(BLOCKS / (key + ".json"), {
        "image": key + ".png", "text": text.strip(), "language": language,
        "handwriting": handwriting, "reviewed": True,
        "document_id": hashlib.sha256(image.tobytes() + str(image.shape).encode()).hexdigest(),
    })
    return key


def _reviewed():
    for path in (ROOT / "reviewed").glob("*.json"):
        try:
            item = json.loads(path.read_text(encoding="utf-8"))
            if item.get("reviewed") and item.get("original_fields"):
                yield item
        except (OSError, ValueError):
            continue


def get_training_count():
    return sum(1 for _ in (ROOT / "reviewed").glob("*.json"))


def train_self_learning():
    """Learn repeated field corrections from distinct reviewed documents."""
    from collections import Counter, defaultdict
    counts = defaultdict(Counter)
    for item in _reviewed():
        for field, corrected in item["corrected_fields"].items():
            original = item["original_fields"].get(field, "").strip()
            corrected = corrected.strip()
            if original and corrected:
                counts[(field, original)][corrected] += 1
    rules = {}
    for (field, original), votes in counts.items():
        corrected, n = votes.most_common(1)[0]
        if corrected != original and n >= 2 and n == sum(votes.values()):
            rules.setdefault(field, {})[original] = corrected
    _write_json(RULES, rules)
    return {"rules": sum(map(len, rules.values()))}


def apply_corrections(fields):
    try:
        rules = json.loads(RULES.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return dict(fields)
    return {key: rules.get(key, {}).get(value.strip(), value) for key, value in fields.items()}
