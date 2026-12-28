import csv
from io import BytesIO, StringIO
import json
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from src import dataset_intake
from src.training_jobs import has_training_pairs
from scripts.prepare_surya_parquet import decode_image


class DatasetIntakeTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.import_dir = self.root / "importDatasets"
        self.import_dir.mkdir()
        self.raw_dir = self.root / "raw"
        self.training_dir = self.root / "self_learning"

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def _metadata(image: str = "image.png") -> bytes:
        return json.dumps({
            "image": image,
            "text": "recognized text",
            "document_id": "document-1",
            "reviewed": True,
        }).encode("utf-8")

    def _prepared_folder(self, folder: Path) -> None:
        folder.mkdir()
        (folder / "image.png").write_bytes(b"image")
        (folder / "image.json").write_bytes(self._metadata())

    @staticmethod
    def _process(output: str, return_code: int = 0):
        class Process:
            def __init__(self):
                self.stdout = StringIO(output)

            def wait(self):
                return return_code

        return Process()

    def test_prepared_folder_is_imported_once(self):
        self._prepared_folder(self.import_dir / "prepared")

        with patch.object(dataset_intake, "TRAINING_DATA_DIR", self.training_dir):
            first = dataset_intake.import_available_sources(self.import_dir)
            second = dataset_intake.import_available_sources(self.import_dir)

        self.assertTrue(first[0].training_ready)
        self.assertTrue(has_training_pairs(first[0].destinations[0]))
        self.assertFalse((self.import_dir / "prepared").exists())
        self.assertFalse((self.import_dir / dataset_intake.MANIFEST_NAME).exists())
        self.assertEqual(second, [])

    def test_source_cleanup_failure_is_retried_without_reimporting(self):
        self._prepared_folder(self.import_dir / "prepared")
        with (
            patch.object(dataset_intake, "TRAINING_DATA_DIR", self.training_dir),
            patch.object(
                dataset_intake,
                "_remove_import_source",
                side_effect=PermissionError("permission denied"),
            ),
        ):
            first = dataset_intake.import_available_sources(self.import_dir)

        self.assertIsNotNone(first[0].cleanup_error)
        self.assertTrue((self.import_dir / "prepared").exists())
        destination = first[0].destinations[0]

        with patch.object(dataset_intake, "TRAINING_DATA_DIR", self.training_dir):
            second = dataset_intake.import_available_sources(self.import_dir)

        self.assertTrue(second[0].skipped)
        self.assertIsNone(second[0].cleanup_error)
        self.assertFalse((self.import_dir / "prepared").exists())
        self.assertEqual(second[0].destinations[0], destination)

    def test_parquet_shards_are_converted_with_filename_splits(self):
        (self.import_dir / "train-000.parquet").write_bytes(b"train")
        (self.import_dir / "test-000.parquet").write_bytes(b"test")

        def prepare(command, **kwargs):
            self.assertEqual(kwargs["stdout"], subprocess.PIPE)
            self.assertEqual(kwargs["stderr"], subprocess.STDOUT)
            self.assertTrue(kwargs["text"])
            output = Path(command[command.index("--output") + 1])
            split = command[command.index("--split") + 1]
            split_dir = output / split
            split_dir.mkdir(parents=True, exist_ok=True)
            (split_dir / "image.png").write_bytes(b"image")
            (split_dir / "image.json").write_bytes(self._metadata())
            return self._process("converted\n")

        output_lines = []
        with (
            patch.object(dataset_intake, "TRAINING_DATA_DIR", self.training_dir),
            patch("src.dataset_intake.subprocess.Popen", side_effect=prepare) as run,
        ):
            outcomes = dataset_intake.import_available_sources(
                self.import_dir,
                on_output=output_lines.append,
            )

        destination = outcomes[0].destinations[0]
        self.assertTrue(outcomes[0].training_ready)
        self.assertEqual(run.call_count, 2)
        self.assertTrue((destination / "train" / "image.json").is_file())
        self.assertTrue((destination / "test" / "image.json").is_file())
        self.assertFalse((self.import_dir / "train-000.parquet").exists())
        self.assertFalse((self.import_dir / "test-000.parquet").exists())
        self.assertTrue(any(line.startswith("$ ") for line in output_lines))
        self.assertIn("converted", output_lines)

    def test_failed_parquet_import_keeps_source_for_retry(self):
        source = self.import_dir / "train.parquet"
        source.write_bytes(b"invalid parquet")
        with (
            patch.object(dataset_intake, "TRAINING_DATA_DIR", self.training_dir),
            patch(
                "src.dataset_intake.subprocess.Popen",
                return_value=self._process("invalid parquet schema\n", return_code=1),
            ),
        ):
            outcome = dataset_intake.import_available_sources(self.import_dir)[0]

        self.assertIn("invalid parquet schema", outcome.error)
        self.assertTrue(source.is_file())

    def test_preparer_streams_command_and_child_output(self):
        lines = []
        with patch(
            "src.dataset_intake.subprocess.Popen",
            return_value=self._process("processing row 1\nfinished\n"),
        ):
            output = dataset_intake._run_preparer(
                ["python", "prepare.py"],
                "test preparation",
                lines.append,
            )

        self.assertEqual(lines, ["$ python prepare.py", "processing row 1", "finished"])
        self.assertIn("finished", output)

    def test_parquet_image_struct_bytes_are_decoded(self):
        buffer = BytesIO()
        Image.new("RGB", (3, 4), "white").save(buffer, format="PNG")

        image = decode_image({"bytes": buffer.getvalue(), "path": None}, ())

        self.assertIsNotNone(image)
        self.assertEqual(image.size, (3, 4))

    def test_suchinthana_folder_is_prepared_without_moving_source(self):
        source = self.import_dir / "suchinthana"
        (source / "out").mkdir(parents=True)
        (source / "out" / "sample.png").write_bytes(b"image")
        with (source / "labels.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["Filename", "Text"])
            writer.writeheader()
            writer.writerow({"Filename": "sample.png", "Text": "සිංහල"})

        with (
            patch.object(dataset_intake, "TRAINING_DATA_DIR", self.training_dir),
        ):
            outcomes = dataset_intake.import_available_sources(self.import_dir)

        self.assertTrue(outcomes[0].training_ready)
        self.assertEqual(len(outcomes[0].destinations), 1)
        training_output = outcomes[0].destinations[0]
        self.assertFalse(source.exists())
        self.assertTrue(has_training_pairs(training_output))

    def test_uploaded_suchinthana_zip_is_routed_and_prepared(self):
        csv_data = "Filename,Text\nsample.png,සිංහල\n"
        stream = BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            archive.writestr("source/labels.csv", csv_data)
            archive.writestr("source/out/sample.png", b"image")

        with (
            patch.object(dataset_intake, "RAW_DATA_DIR", self.raw_dir),
            patch.object(dataset_intake, "TRAINING_DATA_DIR", self.training_dir),
        ):
            outcome = dataset_intake.import_uploaded_zip(stream.getvalue(), "incoming.zip")

        self.assertTrue(outcome.training_ready)
        self.assertTrue(any(path.parent == self.raw_dir for path in outcome.destinations))
        self.assertTrue(any(has_training_pairs(path) for path in outcome.destinations))

    def test_raw_zip_does_not_duplicate_its_extracted_destination(self):
        zip_path = self.import_dir / "raw.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            archive.writestr("source.txt", "raw")

        with (
            patch.object(dataset_intake, "RAW_DATA_DIR", self.raw_dir),
            patch.object(dataset_intake, "TRAINING_DATA_DIR", self.training_dir),
        ):
            outcomes = dataset_intake.import_available_sources(self.import_dir)

        self.assertFalse(outcomes[0].training_ready)
        self.assertEqual(len(outcomes[0].destinations), 1)
        self.assertEqual(outcomes[0].destinations[0].parent, self.raw_dir)
        self.assertFalse(zip_path.exists())


if __name__ == "__main__":
    unittest.main()
