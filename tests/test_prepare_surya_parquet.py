import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from scripts.prepare_surya_parquet import main


class PrepareSuryaParquetTests(unittest.TestCase):
    def test_converts_files_with_different_extra_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first_image = io.BytesIO()
            Image.new("RGB", (3, 4), "white").save(first_image, format="PNG")
            second_image = io.BytesIO()
            Image.new("RGB", (5, 6), "black").save(second_image, format="PNG")

            image_type = pa.struct([
                pa.field("bytes", pa.binary()),
                pa.field("path", pa.string()),
            ])
            first_path = root / "first.parquet"
            second_path = root / "second.parquet"
            pq.write_table(pa.table({
                "image": pa.array([{"bytes": first_image.getvalue(), "path": None}], type=image_type),
                "text": ["first row"],
            }), first_path)
            pq.write_table(pa.table({
                "year": ["2026"],
                "text": ["second row"],
                "image": pa.array([{"bytes": second_image.getvalue(), "path": None}], type=image_type),
            }), second_path)

            output = root / "output"
            with (
                patch("sys.argv", [
                    "prepare_surya_parquet.py",
                    "--input",
                    str(first_path),
                    str(second_path),
                    "--output",
                    str(output),
                ]),
                patch("sys.stdout", new_callable=io.StringIO),
            ):
                main()

            metadata_files = sorted((output / "train").glob("*.json"))
            records = [json.loads(path.read_text(encoding="utf-8")) for path in metadata_files]
            self.assertEqual({record["text"] for record in records}, {"first row", "second row"})
            self.assertEqual(len(records), 2)


if __name__ == "__main__":
    unittest.main()
