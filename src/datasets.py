"""Dataset management for the Intelligent Form & Invoice Auditor.

Handles:
- Registering raw documents (PDF/JPG/PNG) dropped into data/raw/
- Tracking processed/enhanced versions in data/processed/
- Managing a test/evaluation set in data/test/
- Storing ground-truth field values in data/ground_truth/ for accuracy metrics
- Train/test split helpers for future model fine-tuning (LoRA, etc.)

You add your own datasets by placing files in data/raw/ (and optionally
data/ground_truth/), then refresh in the app. No code changes needed later.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional
import csv
import json
import shutil
import uuid
from datetime import datetime, timezone

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
RAW_DIR = DATA_ROOT / "raw"
PROCESSED_DIR = DATA_ROOT / "processed"
TEST_DIR = DATA_ROOT / "test"
GROUND_TRUTH_DIR = DATA_ROOT / "ground_truth"
MODELS_DIR = DATA_ROOT / "models"
EXPORT_DIR = DATA_ROOT / "exports"

SUPPORTED_EXTENSIONS = {".pdf", ".jpg", ".jpeg", ".png"}


def ensure_dirs() -> None:
    for d in (RAW_DIR, PROCESSED_DIR, TEST_DIR, GROUND_TRUTH_DIR, MODELS_DIR, EXPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)


@dataclass
class DatasetItem:
    item_id: str
    name: str
    original_path: str
    processed_path: Optional[str] = None
    ground_truth_path: Optional[str] = None
    split: str = "raw"  # "raw" | "test" | "train"
    added_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    tags: list[str] = field(default_factory=list)


class DatasetManager:
    def __init__(self, data_root: str | Path = DATA_ROOT):
        self.root = Path(data_root)
        ensure_dirs()
        self._index_path = self.root / "index.json"
        self.items: dict[str, DatasetItem] = {}
        self._load_index()

    # ------------------------------------------------------------------ #
    # Index persistence
    # ------------------------------------------------------------------ #
    def _load_index(self) -> None:
        if self._index_path.exists():
            try:
                with open(self._index_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for it in data.get("items", []):
                    item = DatasetItem(**it)
                    self.items[item.item_id] = item
            except Exception:  # pragma: no cover - corrupt index
                self.items = {}

    def _save_index(self) -> None:
        payload = {
            "items": [
                {
                    "item_id": it.item_id,
                    "name": it.name,
                    "original_path": it.original_path,
                    "processed_path": it.processed_path,
                    "ground_truth_path": it.ground_truth_path,
                    "split": it.split,
                    "added_at": it.added_at,
                    "tags": it.tags,
                }
                for it in self.items.values()
            ]
        }
        with open(self._index_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    # ------------------------------------------------------------------ #
    # Registration / discovery
    # ------------------------------------------------------------------ #
    def scan_raw(self) -> list[str]:
        """Scan data/raw/ for new files and register them. Returns new item IDs."""
        ensure_dirs()
        new_ids: list[str] = []
        indexed_paths = {it.original_path for it in self.items.values()}
        for path in sorted(RAW_DIR.iterdir()):
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            # Skip if already indexed by original_path
            if str(path) in indexed_paths:
                continue
            item_id = f"DS-{uuid.uuid4().hex[:8].upper()}"
            item = DatasetItem(
                item_id=item_id,
                name=path.name,
                original_path=str(path),
                split="raw",
            )
            self.items[item_id] = item
            indexed_paths.add(str(path))
            new_ids.append(item_id)
        if new_ids:
            self._save_index()
        return new_ids

    def list_items(
        self,
        split: str | None = None,
        tag: str | None = None,
        limit: int | None = None,
    ) -> list[DatasetItem]:
        result = list(self.items.values())
        if split:
            result = [it for it in result if it.split == split]
        if tag:
            result = [it for it in result if tag in it.tags]
        result.sort(key=lambda it: it.added_at, reverse=True)
        if limit is not None:
            result = result[:limit]
        return result

    def get_item(self, item_id: str) -> Optional[DatasetItem]:
        return self.items.get(item_id)

    # ------------------------------------------------------------------ #
    # Ground truth
    # ------------------------------------------------------------------ #
    def set_ground_truth(self, item_id: str, fields: dict[str, str]) -> str:
        """Save ground-truth field values for an item (used for accuracy eval)."""
        item = self.get_item(item_id)
        if not item:
            raise KeyError(f"Unknown dataset item: {item_id}")
        gt_path = GROUND_TRUTH_DIR / f"{item_id}.json"
        with open(gt_path, "w", encoding="utf-8") as f:
            json.dump(
                {"item_id": item_id, "name": item.name, "fields": fields},
                f,
                indent=2,
                ensure_ascii=False,
            )
        item.ground_truth_path = str(gt_path)
        self._save_index()
        return str(gt_path)

    def get_ground_truth(self, item_id: str) -> Optional[dict[str, str]]:
        item = self.get_item(item_id)
        if not item or not item.ground_truth_path:
            return None
        path = Path(item.ground_truth_path)
        if not path.exists():
            return None
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("fields", {})

    # ------------------------------------------------------------------ #
    # Train / test split
    # ------------------------------------------------------------------ #
    def move_to_test(self, item_id: str) -> None:
        item = self.get_item(item_id)
        if not item:
            raise KeyError(f"Unknown dataset item: {item_id}")
        src = Path(item.original_path)
        dst = TEST_DIR / src.name
        if src.exists() and not dst.exists():
            shutil.copy2(src, dst)
        item.split = "test"
        self._save_index()

    def move_to_raw(self, item_id: str) -> None:
        item = self.get_item(item_id)
        if not item:
            raise KeyError(f"Unknown dataset item: {item_id}")
        item.split = "raw"
        self._save_index()

    def tag(self, item_id: str, tag: str) -> None:
        item = self.get_item(item_id)
        if not item:
            raise KeyError(f"Unknown dataset item: {item_id}")
        if tag not in item.tags:
            item.tags.append(tag)
            self._save_index()

    # ------------------------------------------------------------------ #
    # Stats
    # ------------------------------------------------------------------ #
    def stats(self) -> dict[str, int]:
        return {
            "total": len(self.items),
            "raw": sum(1 for it in self.items.values() if it.split == "raw"),
            "test": sum(1 for it in self.items.values() if it.split == "test"),
            "with_ground_truth": sum(
                1 for it in self.items.values() if it.ground_truth_path
            ),
        }


# Singleton instance
dataset_manager = DatasetManager()
