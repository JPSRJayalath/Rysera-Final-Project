"""
Rysera — Form & Invoice Auditor
Desktop launcher using PyWebView.

Starts Streamlit on a free localhost port in the background, then opens a
native desktop window pointing at it. No browser tab or "localhost" URL to
manage — the app feels like a real desktop application.

Usage:
    python run_desktop.py
"""

from __future__ import annotations

import atexit
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TextIO

from src.auth import clear_session
from src.model_setup import prepare_models

try:
    import webview  # type: ignore
except ImportError as exc:  # pragma: no cover
    print("PyWebView is not installed. Run: pip install pywebview")
    raise

PROJECT_ROOT = Path(__file__).resolve().parent
APP_ENTRY = PROJECT_ROOT / "app.py"
LOG_FILE = PROJECT_ROOT / "streamlit_desktop.log"


def _is_posix_platform() -> bool:
    return os.name == "posix"


def find_free_port() -> int:
    """Find a free TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_server(url: str, timeout: float = 30.0) -> bool:
    """Poll the Streamlit health endpoint until it reports ready."""
    import urllib.request

    start = time.time()
    health_url = f"{url.rstrip('/')}/_stcore/health"
    while time.time() - start < timeout:
        try:
            with urllib.request.urlopen(health_url, timeout=1.0) as response:
                if response.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def _forward_streamlit_output(stream: TextIO, log: TextIO) -> None:
    """Mirror Streamlit output to the launch terminal and desktop log."""
    with stream:
        for line in stream:
            log.write(line)
            log.flush()
            if sys.stdout is not None:
                sys.stdout.write(line)
                sys.stdout.flush()


def start_streamlit(port: int) -> tuple[subprocess.Popen, TextIO, threading.Thread]:
    """Launch Streamlit and forward its output to the launch terminal."""
    env = os.environ.copy()
    env["STREAMLIT_SERVER_HEADLESS"] = "true"
    env["STREAMLIT_SERVER_PORT"] = str(port)
    env["STREAMLIT_SERVER_ENABLE_CORS"] = "false"
    env["STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION"] = "false"
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    env["STREAMLIT_SERVER_ADDRESS"] = "127.0.0.1"

    log = LOG_FILE.open("w", encoding="utf-8")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(APP_ENTRY),
            "--server.address",
            "127.0.0.1",
            "--server.port",
            str(port),
            "--server.headless",
            "true",
            "--browser.gatherUsageStats",
            "false",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=_is_posix_platform(),
        cwd=str(PROJECT_ROOT),
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    if proc.stdout is None:
        log.close()
        proc.terminate()
        raise RuntimeError("Could not capture Streamlit output.")
    output_thread = threading.Thread(
        target=_forward_streamlit_output,
        args=(proc.stdout, log),
        daemon=True,
    )
    output_thread.start()
    return proc, log, output_thread


def stop_streamlit(
    proc: subprocess.Popen,
    log: TextIO,
    output_thread: threading.Thread,
) -> None:
    """Terminate the Streamlit process cleanly."""
    if _is_posix_platform():
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    elif proc.poll() is None:
        proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if _is_posix_platform():
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            proc.kill()
        proc.wait()
    output_thread.join()
    log.close()


def configure_macos_camera_access() -> None:
    """Provide the macOS privacy usage description for WKWebView camera access."""
    if sys.platform != "darwin":
        return

    from Foundation import NSBundle

    bundle = NSBundle.mainBundle()
    info = bundle.localizedInfoDictionary() or bundle.infoDictionary()
    if info is None:
        raise RuntimeError("Could not configure the macOS camera usage description.")
    info["NSCameraUsageDescription"] = (
        "Rysera uses the camera only when you choose Camera capture."
    )


def main() -> None:
    clear_session()
    atexit.register(clear_session)
    configure_macos_camera_access()
    prepare_models()
    os.environ["RYSERA_MODELS_PREPARED"] = "1"

    port = find_free_port()
    url = f"http://127.0.0.1:{port}"

    print(f"[Rysera] Starting Streamlit on port {port} ...")
    proc, log, output_thread = start_streamlit(port)

    # Make sure Streamlit is killed when this script exits
    atexit.register(stop_streamlit, proc, log, output_thread)

    # Wait for Streamlit to be ready
    if not wait_for_server(url, timeout=45.0):
        print("[Rysera] ERROR: Streamlit did not start in time. Check streamlit_desktop.log")
        stop_streamlit(proc, log, output_thread)
        sys.exit(1)

    print(f"[Rysera] Streamlit ready. Opening desktop window ...")

    # Open the native PyWebView window
    webview.create_window(
        title="Rysera — Form & Invoice Auditor",
        url=url,
        width=1200,
        height=800,
        min_size=(900, 600),
        resizable=True,
    )
    try:
        webview.start()
    finally:
        clear_session()
        stop_streamlit(proc, log, output_thread)

    print("[Rysera] Desktop app closed.")


if __name__ == "__main__":
    main()
