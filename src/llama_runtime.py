"""Start a local llama server only while invoice AI is in use."""

import atexit
import subprocess
import threading
import time
from contextlib import contextmanager

import requests

LLAMA_MODELS = (
    "ggml-org/gemma-4-E2B-GGUF:Q8_0",
    "ggml-org/gemma-3-4b-it-GGUF:Q4_K_M",
)
MODEL_CONTEXT = {LLAMA_MODELS[0]: 16384, LLAMA_MODELS[1]: 8192}
BASE_URL = "http://127.0.0.1:8081"
_lock = threading.RLock()
_process = None
_model = None
_timer = None


def _stop():
    global _process, _model
    with _lock:
        if _process is not None:
            if _process.poll() is None:
                _process.terminate()
                try:
                    _process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    _process.kill()
                    _process.wait()
            _process = None
            _model = None


atexit.register(_stop)


@contextmanager
def llama_server(model):
    """Reuse the selected model during requests and release it after inactivity."""
    global _process, _model, _timer
    if model not in LLAMA_MODELS:
        raise ValueError("Unsupported llama model.")
    with _lock:
        if _timer is not None:
            _timer.cancel()
        if _process is not None and (_model != model or _process.poll() is not None):
            _stop()
        if _process is None:
            _process = subprocess.Popen(
                ["llama", "serve", "-hf", model, "--no-mmproj",
                 "--offline", "--ctx-size", str(MODEL_CONTEXT[model]),
                 "--parallel", "1", "--host", "127.0.0.1", "--port", "8081"],
                stdin=subprocess.DEVNULL,
            )
            _model = model
            try:
                deadline = time.monotonic() + 180
                while time.monotonic() < deadline:
                    if _process.poll() is not None:
                        raise RuntimeError("llama exited. Check the model cache and terminal output.")
                    try:
                        response = requests.get(BASE_URL + "/health", timeout=1)
                        if response.status_code == 200 and _process.poll() is None:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(0.5)
                else:
                    raise RuntimeError("Timed out loading the llama model.")
            except Exception:
                _stop()
                raise
        try:
            yield BASE_URL
        finally:
            _timer = threading.Timer(60, _stop)
            _timer.daemon = True
            _timer.start()
