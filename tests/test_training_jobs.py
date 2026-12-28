import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src.training_jobs import TrainingJobs


class TrainingJobsSourceTests(unittest.TestCase):
    def test_suchinthana_preparation_requires_an_explicit_source(self):
        with self.assertRaisesRegex(ValueError, "source folder is required"):
            TrainingJobs().start("prepare_suchinthana")

    def test_suchinthana_preparation_uses_the_supplied_source(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "dataset"
            source.mkdir()

            with (
                patch("src.training_jobs.RUNS", root / "runs"),
                patch("src.training_jobs.subprocess.Popen") as popen,
            ):
                TrainingJobs().start("prepare_suchinthana", source=source)

            command = popen.call_args.args[0]
            self.assertEqual(command[-2:], ["--source", str(source)])


if __name__ == "__main__":
    unittest.main()
