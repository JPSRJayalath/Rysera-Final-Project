"""Run the project's preparation and training scripts and retain their output."""
from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
from pathlib import PurePosixPath
import subprocess
import sys
import threading
import uuid

ROOT = Path(__file__).resolve().parents[1]
LEARNING = ROOT / "data" / "self_learning"
RUNS = ROOT / "data" / "training_runs"


class TrainingJobs:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.log_path = None
        self.output = None

    def start(self, action, datasets=(), epochs=1, init_adapter=None, source=None):
        with self.lock:
            if self.process and self.process.poll() is None:
                raise RuntimeError("A job is already running.")
            run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
            RUNS.mkdir(parents=True, exist_ok=True)
            self.log_path = RUNS / (run_id + ".log")
            self.output = None
            if action == "prepare_suchinthana":
                if source is None:
                    raise ValueError("A source folder is required for Suchinthana preparation.")
                command = [
                    sys.executable,
                    "-u",
                    "scripts/prepare_suchinthana.py",
                    "--source",
                    str(source),
                ]
            elif action == "train":
                choices = available_datasets()
                if not datasets or any(d not in choices for d in datasets):
                    raise ValueError("Select at least one available dataset.")
                self.output = ROOT / "models" / "surya-runs" / ("surya_run_" + run_id)
                command = [sys.executable, "-u", "scripts/finetune_surya.py", "--data",
                           *[str(choices[d]) for d in datasets], "--epochs", str(float(epochs)),
                           "--gradient-checkpointing", "--max-image-side", "512",
                           "--max-text-chars", "240", "--output", str(self.output)]
                if init_adapter:
                    adapter = Path(init_adapter)
                    if not (adapter / "adapter_config.json").is_file():
                        raise ValueError("The selected adapter directory is incomplete.")
                    command.extend(["--init-adapter", str(adapter)])
            else:
                raise ValueError("Unknown job.")
            with self.log_path.open("w", encoding="utf-8") as log:
                self.process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)

    def stop(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                self.process.terminate()

    def status(self):
        with self.lock:
            code = self.process.poll() if self.process else None
            return self.process is not None, code, self.log_path, self.output


def available_datasets():
    """Discover folders containing reviewed image/transcription pairs."""
    if not LEARNING.is_dir():
        return {}
    return {p.name: p for p in sorted(LEARNING.iterdir())
            if p.is_dir() and not p.name.startswith(".") and has_training_pairs(p)}


def has_training_pairs(folder: Path, depth: int = 0) -> bool:
    """Return whether a folder contains a reviewed image/text pair."""
    try:
        with os.scandir(folder) as entries:
            entries = list(entries)
        for entry in entries:
            if entry.is_file() and entry.name.endswith(".json"):
                try:
                    if entry.stat().st_size > 1024 * 1024:
                        continue
                    item = json.loads(Path(entry.path).read_text(encoding="utf-8"))
                    if (isinstance(item, dict) and item.get("reviewed") is True
                            and isinstance(item.get("image"), str)
                            and isinstance(item.get("text"), str) and item["text"].strip()
                            and item.get("document_id")):
                        image_ref = PurePosixPath(item["image"].replace("\\", "/"))
                        if image_ref.is_absolute() or any(part == ".." for part in image_ref.parts):
                            continue
                        root = folder.resolve()
                        image = folder.joinpath(*image_ref.parts).resolve(strict=True)
                        image.relative_to(root)
                        if image.is_file():
                            return True
                except (OSError, ValueError):
                    continue
        if depth < 3:
            return any(has_training_pairs(Path(e.path), depth + 1)
                       for e in entries
                       if e.is_dir(follow_symlinks=False) and not e.name.startswith("."))
    except OSError:
        pass
    return False
