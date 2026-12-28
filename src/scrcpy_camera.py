"""Capture an Android camera stream through scrcpy for the desktop app."""

from __future__ import annotations

import atexit
import os
import shutil
import subprocess
import threading
from collections import deque
from typing import BinaryIO

import cv2
import numpy as np


def _scrcpy_command(
    executable: str,
    output_fd: int,
    camera_selection: str,
    orientation: int = 0,
) -> list[str]:
    if orientation not in (0, 90):
        raise ValueError("Phone camera orientation must be 0 or 90 degrees.")
    if not camera_selection.isdecimal():
        raise ValueError("Phone camera selection must be a numeric ID.")
    return [
        executable,
        "--video-source=camera",
        f"--camera-id={camera_selection}",
        "--camera-size=1920x1080",
        "--camera-fps=15",
        "--no-audio",
        "--no-window",
        "--record-format=mkv",
        f"--record=/dev/fd/{output_fd}",
        "--verbosity=warn",
    ] + (["--orientation=90"] if orientation == 90 else [])


class ScrcpyCamera:
    """Read camera frames from scrcpy without requiring a virtual webcam driver."""

    def __init__(
        self,
        camera_selection: str = "0",
        orientation: int = 0,
    ) -> None:
        if not camera_selection.isdecimal():
            raise ValueError("Phone camera selection must be a numeric ID.")
        if orientation not in (0, 90):
            raise ValueError("Phone camera orientation must be 0 or 90 degrees.")
        self.camera_selection = camera_selection
        self.orientation = orientation
        self._scrcpy_path = shutil.which("scrcpy")
        self._ffmpeg_path = shutil.which("ffmpeg")
        if self._scrcpy_path is None:
            raise RuntimeError(
                "scrcpy was not found. Install scrcpy, connect an Android phone "
                "with USB debugging enabled, then try again."
            )
        if self._ffmpeg_path is None:
            raise RuntimeError(
                "ffmpeg was not found. Install ffmpeg to use the Android phone camera."
            )

        self._scrcpy_process: subprocess.Popen[bytes] | None = None
        self._ffmpeg_process: subprocess.Popen[bytes] | None = None
        self._frame: np.ndarray | None = None
        self._lock = threading.Lock()
        self._errors: deque[str] = deque(maxlen=20)
        self._threads: list[threading.Thread] = []
        atexit.register(self.stop)

    def start(self) -> None:
        if self._scrcpy_process is not None:
            raise RuntimeError("This phone camera session has already been started.")

        read_fd, write_fd = os.pipe()
        try:
            try:
                self._scrcpy_process = subprocess.Popen(
                    _scrcpy_command(
                        self._scrcpy_path,
                        write_fd,
                        self.camera_selection,
                        self.orientation,
                    ),
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    pass_fds=(write_fd,),
                )
            except Exception:
                os.close(read_fd)
                raise
        finally:
            os.close(write_fd)

        try:
            self._ffmpeg_process = subprocess.Popen(
                [
                    self._ffmpeg_path,
                    "-nostdin",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "matroska",
                    "-i",
                    "pipe:0",
                    "-an",
                    "-vf",
                    "fps=10",
                    "-f",
                    "image2pipe",
                    "-vcodec",
                    "mjpeg",
                    "-q:v",
                    "4",
                    "pipe:1",
                ],
                stdin=read_fd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except Exception:
            os.close(read_fd)
            self.stop()
            raise
        else:
            os.close(read_fd)

        assert self._scrcpy_process.stderr is not None
        assert self._ffmpeg_process.stderr is not None
        assert self._ffmpeg_process.stdout is not None
        self._threads = [
            threading.Thread(
                target=self._drain_errors,
                args=(self._scrcpy_process.stderr,),
                daemon=True,
            ),
            threading.Thread(
                target=self._drain_errors,
                args=(self._ffmpeg_process.stderr,),
                daemon=True,
            ),
            threading.Thread(
                target=self._read_frames,
                args=(self._ffmpeg_process.stdout,),
                daemon=True,
            ),
        ]
        for thread in self._threads:
            thread.start()

    def latest_frame(self) -> np.ndarray | None:
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    @property
    def camera_label(self) -> str:
        if self.camera_selection == "1":
            label = "Phone Front cam (scrcpy)"
        elif self.camera_selection == "0":
            label = "Phone Back cam (scrcpy)"
        else:
            label = f"Phone cam (scrcpy ID {self.camera_selection})"
        return f"{label}, {self.orientation}°"

    @property
    def is_running(self) -> bool:
        return (
            self._scrcpy_process is not None
            and self._ffmpeg_process is not None
            and self._scrcpy_process.poll() is None
            and self._ffmpeg_process.poll() is None
        )

    @property
    def error_message(self) -> str:
        with self._lock:
            details = "; ".join(self._errors)
        if self._scrcpy_process is not None and self._scrcpy_process.poll() is not None:
            status = (
                f"scrcpy exited with code {self._scrcpy_process.returncode}. "
                "Check that the phone is authorized for USB debugging, runs "
                "Android 12 or newer, and allows camera access."
            )
        elif self._ffmpeg_process is not None and self._ffmpeg_process.poll() is not None:
            status = "The phone camera video stream could not be decoded by ffmpeg."
        else:
            status = "Waiting for the phone camera. Approve any prompt on the phone."
        return f"{status} {details}".strip()

    def stop(self) -> None:
        processes = (self._scrcpy_process, self._ffmpeg_process)
        for process in processes:
            if process is not None and process.poll() is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
        for process in processes:
            if process is None:
                continue
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=1)

    def _drain_errors(self, stream: BinaryIO) -> None:
        for raw_line in iter(stream.readline, b""):
            line = raw_line.decode("utf-8", errors="replace").strip()
            if line:
                with self._lock:
                    self._errors.append(line)

    def _read_frames(self, stream: BinaryIO) -> None:
        buffer = bytearray()
        jpeg_start = b"\xff\xd8"
        jpeg_end = b"\xff\xd9"
        while True:
            chunk = stream.read(8192)
            if not chunk:
                return
            buffer.extend(chunk)
            while True:
                start = buffer.find(jpeg_start)
                if start < 0:
                    buffer[:] = buffer[-1:]
                    break
                end = buffer.find(jpeg_end, start + len(jpeg_start))
                if end < 0:
                    if start:
                        del buffer[:start]
                    break
                image_bytes = bytes(buffer[start : end + len(jpeg_end)])
                del buffer[: end + len(jpeg_end)]
                frame = cv2.imdecode(
                    np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR
                )
                if frame is not None:
                    with self._lock:
                        self._frame = frame
