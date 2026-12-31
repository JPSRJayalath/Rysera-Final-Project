"""Training engine for Surya OCR fine-tuning.

Handles training job management, dataset preparation, and model training
for the admin panel without using terminal commands.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, TextIO
from src.training_jobs import available_datasets, has_training_pairs, RUNS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ADMIN_DIR = DATA_DIR / "admin"
TRAINING_DIR = ADMIN_DIR / "training"
JOBS_FILE = ADMIN_DIR / "training_jobs.json"

# Ensure directories exist
TRAINING_DIR.mkdir(parents=True, exist_ok=True)


def _tee_training_output(stdout: TextIO, log: TextIO, job_id: str) -> None:
    """Write training output to its log file and the launching terminal."""
    prefix = f"[Rysera admin training {job_id}] "
    for line in stdout:
        log.write(line)
        log.flush()
        sys.stdout.write(prefix + line)
        sys.stdout.flush()


@dataclass
class TrainingJob:
    id: str
    name: str
    dataset_folder: str
    status: str  # pending, running, completed, failed
    progress: float  # 0.0 to 1.0
    message: str
    created_at: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    model_output: Optional[str] = None
    error: Optional[str] = None
    logs: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "dataset_folder": self.dataset_folder,
            "status": self.status,
            "progress": self.progress,
            "message": self.message,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "model_output": self.model_output,
            "error": self.error,
            "logs": self.logs,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "TrainingJob":
        return cls(**{k: d.get(k) for k in cls.__dataclass_fields__})


class TrainingManager:
    """Manages Surya OCR fine-tuning jobs."""

    def __init__(self):
        self.jobs: dict[str, TrainingJob] = {}
        self._load_jobs()
        self._current_thread: Optional[threading.Thread] = None

    def _load_jobs(self) -> None:
        if JOBS_FILE.exists():
            try:
                with open(JOBS_FILE, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for jid, jdata in data.items():
                    self.jobs[jid] = TrainingJob.from_dict(jdata)
            except Exception:
                self.jobs = {}

    def _save_jobs(self) -> None:
        JOBS_FILE.parent.mkdir(parents=True, exist_ok=True)
        data = {jid: job.to_dict() for jid, job in self.jobs.items()}
        with open(JOBS_FILE, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def create_job(self, name: str, dataset_folder: str) -> str:
        """Create a new training job. Returns job ID."""
        job_id = f"job_{uuid.uuid4().hex[:8]}"
        job = TrainingJob(
            id=job_id,
            name=name,
            dataset_folder=dataset_folder,
            status="pending",
            progress=0.0,
            message="Queued",
            created_at=datetime.utcnow().isoformat(),
        )
        self.jobs[job_id] = job
        self._save_jobs()
        return job_id

    def get_job(self, job_id: str) -> Optional[TrainingJob]:
        return self.jobs.get(job_id)

    def get_all_jobs(self) -> list[TrainingJob]:
        return sorted(self.jobs.values(), key=lambda j: j.created_at, reverse=True)

    def read_job_output(self, job_id: str, max_bytes: int = 64 * 1024) -> str:
        """Read the latest portion of a job log for display in the admin UI."""
        if max_bytes < 1:
            raise ValueError("max_bytes must be positive.")
        log_path = RUNS / f"{job_id}.log"
        try:
            with log_path.open("rb") as log:
                log.seek(0, 2)
                size = log.tell()
                offset = max(0, size - max_bytes)
                log.seek(offset)
                output = log.read().decode("utf-8", errors="replace")
        except FileNotFoundError:
            return ""
        if offset:
            if "\n" in output:
                output = output.split("\n", 1)[1]
            output = "[Earlier output omitted]\n" + output
        return output

    def start_job(self, job_id: str) -> bool:
        """Start a training job in background thread."""
        job = self.jobs.get(job_id)
        if job is None or job.status != "pending":
            return False
        if self._current_thread and self._current_thread.is_alive():
            return False

        job.status = "running"
        job.started_at = datetime.utcnow().isoformat()
        job.message = "Initializing..."
        self._save_jobs()

        thread = threading.Thread(target=self._run_training, args=(job_id,))
        thread.daemon = True
        self._current_thread = thread
        thread.start()
        return True

    def _run_training(self, job_id: str) -> None:
        """Run the same fine-tuning script used by the main training page."""
        job = self.jobs[job_id]
        try:
            output = PROJECT_ROOT / "models" / "surya-runs" / ("surya_" + job.id)
            RUNS.mkdir(parents=True, exist_ok=True)
            log_path = RUNS / (job.id + ".log")
            command = [sys.executable, "-u", str(PROJECT_ROOT / "scripts/finetune_surya.py"),
                       "--data", job.dataset_folder, "--epochs", "1",
                       "--gradient-checkpointing", "--max-image-side", "512",
                       "--max-text-chars", "240", "--output", str(output)]
            job.message = "Training started. Output is streaming to the terminal and log."
            job.logs.append(f"Training log: {log_path}")
            self._save_jobs()
            with log_path.open("w", encoding="utf-8") as log:
                command_text = shlex.join(command)
                log.write(f"$ {command_text}\n")
                log.flush()
                print(
                    f"[Rysera admin training {job.id}] Running: {command_text}",
                    file=sys.stdout,
                    flush=True,
                )
                process = subprocess.Popen(
                    command,
                    cwd=PROJECT_ROOT,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                )
                if process.stdout is None:
                    raise RuntimeError("Training output stream was not available.")
                with process.stdout as stdout:
                    _tee_training_output(stdout, log, job.id)
                return_code = process.wait()
            if return_code:
                raise RuntimeError(f"Training exited with code {return_code}. See {log_path}")
            job.status = "completed"
            job.progress = 1.0
            job.message = "Training complete."
            job.finished_at = datetime.utcnow().isoformat()
            job.model_output = str(output)
            self._save_jobs()

        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            job.message = f"Failed: {exc}"
            job.finished_at = datetime.utcnow().isoformat()
            self._save_jobs()

    def list_dataset_folders(self) -> list[str]:
        """List prepared datasets and folders created in the dataset manager."""
        folders = [str(path) for path in available_datasets().values()]
        admin_data_dir = ADMIN_DIR / "datasets"
        if admin_data_dir.exists():
            for item in admin_data_dir.iterdir():
                if item.is_dir() and has_training_pairs(item):
                    folders.append(str(item))
        return sorted(folders)

    def create_dataset_folder(self, name: str) -> str:
        """Create a new dataset folder. Returns folder path."""
        admin_data_dir = ADMIN_DIR / "datasets"
        admin_data_dir.mkdir(parents=True, exist_ok=True)
        folder_path = admin_data_dir / name
        folder_path.mkdir(parents=True, exist_ok=True)
        return str(folder_path)
