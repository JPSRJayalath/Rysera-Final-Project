import time
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.http_camera import DEFAULT_HTTP_CAMERA_URL, HttpCameraStream


class HttpCameraStreamTests(unittest.TestCase):
    def test_stream_decodes_latest_frame_from_the_configured_url(self):
        frame = np.full((24, 32, 3), (10, 180, 40), dtype=np.uint8)
        capture = Mock()
        capture.open.return_value = True
        capture.read.return_value = (True, frame)

        with patch("src.http_camera.cv2.VideoCapture", return_value=capture):
            camera = HttpCameraStream()
            try:
                camera.start()
                deadline = time.monotonic() + 2
                latest = None
                while time.monotonic() < deadline and latest is None:
                    latest = camera.latest_frame()
                    time.sleep(0.01)
            finally:
                camera.stop()

        capture.open.assert_called_once()
        self.assertEqual(capture.open.call_args.args[0], DEFAULT_HTTP_CAMERA_URL)
        self.assertIsNotNone(latest)
        np.testing.assert_array_equal(latest, frame)

    def test_open_failure_is_reported_to_the_preview(self):
        capture = Mock()
        capture.open.return_value = False

        with patch("src.http_camera.cv2.VideoCapture", return_value=capture):
            camera = HttpCameraStream()
            camera.start()
            deadline = time.monotonic() + 2
            while camera.is_running and time.monotonic() < deadline:
                time.sleep(0.01)

        self.assertIn("Could not open", camera.error_message)

    def test_rejects_non_http_stream_urls(self):
        with self.assertRaises(ValueError):
            HttpCameraStream("file:///tmp/cam.ts")


if __name__ == "__main__":
    unittest.main()
