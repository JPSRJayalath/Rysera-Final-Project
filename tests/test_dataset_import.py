import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from src.dataset_import import import_dataset_zip
from src.training_jobs import available_datasets


class DatasetImportTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.raw_root = self.root / "raw"
        self.training_root = self.root / "self_learning"

    def tearDown(self):
        self.temp_dir.cleanup()

    @staticmethod
    def _zip(files: dict[str, bytes]) -> bytes:
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as archive:
            for name, content in files.items():
                archive.writestr(name, content)
        return stream.getvalue()

    def test_routes_reviewed_pairs_to_training_data(self):
        metadata = {
            "image": "sample.png",
            "text": "recognized text",
            "document_id": "doc-1",
            "reviewed": True,
        }
        archive = self._zip({
            "images/sample.png": b"image",
            "images/sample.json": json.dumps(metadata).encode("utf-8"),
        })

        result = import_dataset_zip(
            archive, "my-data.zip",
            raw_root=self.raw_root,
            training_root=self.training_root,
        )

        self.assertTrue(result.training_ready)
        self.assertEqual(result.training_example_count, 1)
        self.assertEqual(result.destination.parent, self.training_root)
        self.assertTrue((result.destination / "images/sample.png").is_file())

    def test_routes_unlabeled_sources_to_raw_data(self):
        result = import_dataset_zip(
            self._zip({"images/sample.png": b"image"}),
            "my-data.zip",
            raw_root=self.raw_root,
            training_root=self.training_root,
        )

        self.assertFalse(result.training_ready)
        self.assertEqual(result.destination.parent, self.raw_root)

    def test_rejects_path_traversal(self):
        with self.assertRaisesRegex(ValueError, "unsafe file path"):
            import_dataset_zip(
                self._zip({"../outside.txt": b"no"}),
                "bad.zip",
                raw_root=self.raw_root,
                training_root=self.training_root,
            )

        self.assertFalse((self.root / "outside.txt").exists())

    def test_import_does_not_overwrite_existing_dataset(self):
        self.raw_root.mkdir(parents=True)
        existing = self.raw_root / "my-data"
        existing.mkdir()
        (existing / "keep.txt").write_text("keep", encoding="utf-8")

        result = import_dataset_zip(
            self._zip({"new.txt": b"new"}),
            "my-data.zip",
            raw_root=self.raw_root,
            training_root=self.training_root,
        )

        self.assertEqual(result.destination.name, "my-data_2")
        self.assertEqual((existing / "keep.txt").read_text(encoding="utf-8"), "keep")

    def test_large_import_is_discovered_as_training_ready(self):
        files = {}
        for index in range(130):
            image_name = f"{index:03}.png"
            files[image_name] = b"image"
        for index in range(130):
            image_name = f"{index:03}.png"
            metadata = {
                "image": image_name,
                "text": f"sample {index}",
                "document_id": f"doc-{index}",
                "reviewed": True,
            }
            files[f"{index:03}.json"] = json.dumps(metadata).encode("utf-8")
        imported = import_dataset_zip(
            self._zip(files),
            "large.zip",
            raw_root=self.raw_root,
            training_root=self.training_root,
        )

        with patch("src.training_jobs.LEARNING", self.training_root):
            self.assertIn(imported.destination.name, available_datasets())


if __name__ == "__main__":
    unittest.main()
