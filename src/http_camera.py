"""Read a local HTTP video stream for the desktop camera preview."""

from __future__ import annotations

import atexit
import threading
from urllib.parse import urlsplit

import cv2
import numpy as np

DEFAULT_HTTP_CAMERA_URL = "http://127.0.0.1:8765/cam.ts"


class HttpCameraStream:
    """Read the latest frame from an HTTP video stream using OpenCV/FFmpeg."""

    def __init__(self, url: str = DEFAULT_HTTP_CAMERA_URL) -> None:
        parsed_url = urlsplit(url)
        if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
            raise ValueError("Camera stream URL must be a valid HTTP or HTTPS URL.")

        self.url = url
        self._frame: np.ndarray | None = None
        self._error: str | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        atexit.register(self.stop)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("This HTTP camera stream has already been started.")

        self._stop_event.clear()
        with self._lock:
            self._frame = None
            self._error = None
        self._thread = threading.Thread(
            target=self._read_frames,
            name="http-camera-stream",
            daemon=True,
        )
        self._thread.start()

    def latest_frame(self) -> np.ndarray | None:
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    @property
    def camera_label(self) -> str:
        return "HTTP camera stream"

    @property
    def is_running(self) -> bool:
        return (
            self._thread is not None
            and self._thread.is_alive()
            and not self._stop_event.is_set()
            and self._error is None
        )

    @property
    def error_message(self) -> str:
        with self._lock:
            if self._error:
                return f"HTTP camera stream failed: {self._error}"
        return f"Waiting for a video frame from {self.url}."

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=3)

    def _read_frames(self) -> None:
        capture = cv2.VideoCapture()
        try:
            opened = capture.open(
                self.url,
                cv2.CAP_FFMPEG,
                [
                    cv2.CAP_PROP_OPEN_TIMEOUT_MSEC,
                    5000,
                    cv2.CAP_PROP_READ_TIMEOUT_MSEC,
                    1000,
                ],
            )
            if not opened:
                with self._lock:
                    self._error = f"Could not open {self.url}."
                return

            consecutive_failures = 0
            while not self._stop_event.is_set():
                success, frame = capture.read()
                if success and frame is not None:
                    consecutive_failures = 0
                    with self._lock:
                        self._frame = frame
                else:
                    consecutive_failures += 1
                    if consecutive_failures >= 5:
                        with self._lock:
                            self._error = f"No video frames received from {self.url}."
                        return
                    self._stop_event.wait(0.1)
                    continue
                self._stop_event.wait(0.03)
        except cv2.error as exc:
            with self._lock:
                self._error = str(exc)
        finally:
            capture.release()
