import tempfile
import unittest
from pathlib import Path

from src.phone_inbox import list_phone_captures


class PhoneInboxTests(unittest.TestCase):
    def test_lists_newest_names_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(list_phone_captures(root / "missing"), [])
            for name in ("phone_001.jpg", "phone_002.jpg", "phone_003.tmp", "other.jpg"):
                (root / name).write_bytes(b"test")
            self.assertEqual(
                [p.name for p in list_phone_captures(root)],
                ["phone_002.jpg", "phone_001.jpg"],
            )


if __name__ == "__main__":
    unittest.main()
