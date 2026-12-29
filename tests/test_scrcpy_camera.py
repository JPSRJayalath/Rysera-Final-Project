import base64
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.scrcpy_camera import ScrcpyCamera, _scrcpy_command


class ScrcpyCameraCommandTests(unittest.TestCase):
    def test_back_camera_uses_scrcpy_id_zero(self):
        command = _scrcpy_command("scrcpy", 12, "0")

        self.assertIn("--video-source=camera", command)
        self.assertIn("--camera-id=0", command)
        self.assertNotIn("--camera-size=1920x1080", command)
        self.assertIn("--video-bit-rate=20M", command)
        self.assertIn("--camera-fps=30", command)
        self.assertIn("--no-audio", command)
        self.assertIn("--no-window", command)
        self.assertIn("--record=/dev/fd/12", command)

    def test_camera_id_zero_supports_original_and_ninety_degree_orientation(self):
        original = _scrcpy_command("scrcpy", 8, "0")
        rotated = _scrcpy_command("scrcpy", 8, "0", orientation=90)

        for command in (original, rotated):
            self.assertIn("--camera-id=0", command)
            self.assertNotIn("--camera-size=1920x1080", command)
            self.assertIn("--video-bit-rate=20M", command)
            self.assertIn("--camera-fps=30", command)
            self.assertIn("--no-audio", command)
        self.assertNotIn("--orientation=90", original)
        self.assertIn("--orientation=90", rotated)

    def test_front_camera_uses_scrcpy_id_one(self):
        command = _scrcpy_command("scrcpy", 8, "1")

        self.assertIn("--camera-id=1", command)

    def test_invalid_camera_selection_is_rejected(self):
        with self.assertRaises(ValueError):
            _scrcpy_command("scrcpy", 4, "front")

    def test_invalid_orientation_is_rejected(self):
        with self.assertRaises(ValueError):
            _scrcpy_command("scrcpy", 4, "0", orientation=180)

    def test_camera_decodes_frames_from_the_scrcpy_record_pipe(self):
        image = np.full((24, 32, 3), (10, 180, 40), dtype=np.uint8)
        success, encoded = cv2.imencode(".jpg", image)
        self.assertTrue(success)
        image_base64 = base64.b64encode(encoded.tobytes()).decode("ascii")

        with tempfile.TemporaryDirectory() as temp_dir:
            scrcpy_script = Path(temp_dir) / "scrcpy"
            ffmpeg_script = Path(temp_dir) / "ffmpeg"
            scrcpy_script.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "record = next(arg.split('=', 1)[1] for arg in sys.argv "
                "if arg.startswith('--record='))\n"
                "with open(record, 'wb') as output:\n"
                "    output.write(b'test stream')\n",
                encoding="utf-8",
            )
            ffmpeg_script.write_text(
                f"#!{sys.executable}\n"
                "import base64\n"
                "import sys\n"
                "sys.stdin.buffer.read()\n"
                f"sys.stdout.buffer.write(base64.b64decode('{image_base64}'))\n",
                encoding="utf-8",
            )
            scrcpy_script.chmod(0o755)
            ffmpeg_script.chmod(0o755)

            with patch(
                "src.scrcpy_camera.shutil.which",
                side_effect=[str(scrcpy_script), str(ffmpeg_script)],
            ):
                camera = ScrcpyCamera(camera_selection="0")
            try:
                camera.start()
                deadline = time.monotonic() + 3
                frame = None
                while time.monotonic() < deadline and frame is None:
                    frame = camera.latest_frame()
                    time.sleep(0.02)
            finally:
                camera.stop()

        self.assertIsNotNone(frame)
        self.assertEqual(frame.shape[:2], (24, 32))


if __name__ == "__main__":
    unittest.main()
