import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.training_manager import TrainingJob, TrainingManager


class TrainingManagerOutputTests(unittest.TestCase):
    def test_training_output_is_streamed_and_saved_to_log(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            jobs_file = root / "admin" / "jobs.json"
            runs_dir = root / "training_runs"
            console = io.StringIO()

            class CompletedProcess:
                stdout = io.StringIO("epoch 1 started\ntraining complete\n")

                def wait(self):
                    return 0

            job = TrainingJob(
                id="job_test123",
                name="Test training",
                dataset_folder=str(root / "dataset"),
                status="running",
                progress=0.0,
                message="Initializing...",
                created_at="2026-01-01T00:00:00",
            )

            with (
                patch("src.training_manager.JOBS_FILE", jobs_file),
                patch("src.training_manager.RUNS", runs_dir),
                patch("src.training_manager.DATA_DIR", root / "data"),
                patch("src.training_manager.PROJECT_ROOT", root),
                patch("src.training_manager.subprocess.Popen", return_value=CompletedProcess()),
                patch("src.training_manager.sys.stdout", console),
            ):
                manager = TrainingManager()
                manager.jobs = {job.id: job}
                manager._run_training(job.id)
                self.assertIn("training complete", manager.read_job_output(job.id))

            log_path = runs_dir / f"{job.id}.log"
            log = log_path.read_text(encoding="utf-8")
            self.assertEqual(job.status, "completed")
            self.assertIn("epoch 1 started", log)
            self.assertIn("training complete", log)
            self.assertIn("Running:", console.getvalue())
            self.assertIn("epoch 1 started", console.getvalue())
            self.assertIn("training complete", console.getvalue())

    def test_job_output_reads_a_bounded_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            runs_dir = Path(directory)
            log_path = runs_dir / "job_output.log"
            log_path.write_text("first line\nsecond line\nthird line", encoding="utf-8")
            manager = TrainingManager()

            with patch("src.training_manager.RUNS", runs_dir):
                output = manager.read_job_output("job_output", max_bytes=16)

            self.assertTrue(output.startswith("[Earlier output omitted]\n"))
            self.assertIn("third line", output)


if __name__ == "__main__":
    unittest.main()
