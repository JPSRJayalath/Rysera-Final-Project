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
import socket
import subprocess
import sys
import time
from pathlib import Path

try:
    import webview  # type: ignore
except ImportError as exc:  # pragma: no cover
    print("PyWebView is not installed. Run: pip install pywebview")
    raise

PROJECT_ROOT = Path(__file__).resolve().parent
APP_ENTRY = PROJECT_ROOT / "app.py"
LOG_FILE = PROJECT_ROOT / "streamlit_desktop.log"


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


def start_streamlit(port: int) -> tuple[subprocess.Popen, object]:
    """Launch Streamlit on the given port as a background process."""
    env = os.environ.copy()
    env["STREAMLIT_SERVER_HEADLESS"] = "true"
    env["STREAMLIT_SERVER_PORT"] = str(port)
    env["STREAMLIT_SERVER_ENABLE_CORS"] = "false"
    env["STREAMLIT_SERVER_ENABLE_XSRF_PROTECTION"] = "false"
    env["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    env["STREAMLIT_SERVER_ADDRESS"] = "127.0.0.1"

    log = open(LOG_FILE, "w", encoding="utf-8")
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
        stdout=log,
        stderr=log,
        cwd=str(PROJECT_ROOT),
        env=env,
    )
    return proc, log


def stop_streamlit(proc: subprocess.Popen, log) -> None:
    """Terminate the Streamlit process cleanly."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    try:
        log.close()
    except Exception:
        pass


def main() -> None:
    port = find_free_port()
    url = f"http://127.0.0.1:{port}"

    print(f"[Rysera] Starting Streamlit on port {port} ...")
    proc, log = start_streamlit(port)

    # Make sure Streamlit is killed when this script exits
    atexit.register(stop_streamlit, proc, log)

    # Wait for Streamlit to be ready
    if not wait_for_server(url, timeout=45.0):
        print("[Rysera] ERROR: Streamlit did not start in time. Check streamlit_desktop.log")
        stop_streamlit(proc, log)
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
    webview.start()

    # Window closed — shut down Streamlit
    stop_streamlit(proc, log)
    print("[Rysera] Desktop app closed.")


if __name__ == "__main__":
    main()
