"""Start a local llama server only while invoice AI is in use."""

import atexit
import socket
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager

import requests
from src.model_catalog import DEFAULT_INVOICE_MODEL, discover_invoice_models

MODEL_LABELS, MODEL_PATHS = discover_invoice_models()
LLAMA_MODELS = tuple(MODEL_LABELS)
MODEL_LABELS = {
    model: label + (" · download pending" if model not in MODEL_PATHS else "")
    for model, label in MODEL_LABELS.items()
}
DEFAULT_LLAMA_MODEL = DEFAULT_INVOICE_MODEL
MODEL_CONTEXT = {model: 8192 for model in LLAMA_MODELS}
MODEL_CONTEXT["ggml-org/gemma-4-E2B-GGUF:Q8_0"] = 16384
BASE_URL = "http://127.0.0.1:8081"
_lock = threading.RLock()
_process = None
_model = None
_output = None
_base_url = None


def _stop():
    global _process, _model, _output, _base_url
    with _lock:
        if _process is not None:
            if _process.poll() is None:
                print(f"[Rysera AI] Stopping llama for {_model}", flush=True)
                _process.terminate()
                try:
                    _process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    _process.kill()
                    _process.wait()
            _process = None
            _model = None
        if _output is not None:
            _output.close()
            _output = None
        _base_url = None


def _available_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _startup_detail():
    """Return a short tail of the server output after it exits."""
    if _output is None:
        return ""
    _output.flush()
    _output.seek(0, 2)
    size = _output.tell()
    _output.seek(max(0, size - 3000))
    return _output.read().decode("utf-8", errors="replace").strip()


atexit.register(_stop)


@contextmanager
def llama_server(model):
    """Run the selected model for a request, then release its memory immediately."""
    global _process, _model, _output, _base_url
    if model not in LLAMA_MODELS:
        raise ValueError("Unsupported llama model.")
    with _lock:
        if _process is not None and (_model != model or _process.poll() is not None):
            _stop()
        if _process is None:
            if model not in MODEL_PATHS or not MODEL_PATHS[model].is_file():
                raise RuntimeError(
                    f"Model files are missing for {model}. Restart Rysera to download them "
                    "into the project models directory."
                )
            port = _available_port()
            _base_url = f"http://127.0.0.1:{port}"
            print(f"[Rysera AI] Starting llama with {model} on port {port}", flush=True)
            started = time.monotonic()
            _output = tempfile.TemporaryFile(mode="w+b")
            try:
                model_args = ["--model", str(MODEL_PATHS[model])]
                _process = subprocess.Popen(
                    ["llama", "serve", *model_args, "--no-mmproj",
                     "--offline", "--ctx-size", str(MODEL_CONTEXT[model]),
                     "--parallel", "1", "--host", "127.0.0.1", "--port", str(port)],
                    stdin=subprocess.DEVNULL, stdout=_output, stderr=subprocess.STDOUT,
                )
            except OSError as exc:
                _stop()
                raise RuntimeError(f"Could not start llama: {exc}") from exc
            _model = model
            try:
                deadline = time.monotonic() + 180
                while time.monotonic() < deadline:
                    if _process.poll() is not None:
                        detail = _startup_detail()
                        raise RuntimeError(
                            f"llama could not start {model}. Server output: {detail or 'none'}"
                        )
                    try:
                        response = requests.get(_base_url + "/health", timeout=1)
                        if response.status_code == 200 and _process.poll() is None:
                            break
                    except requests.RequestException:
                        pass
                    time.sleep(0.5)
                else:
                    raise RuntimeError("Timed out loading the llama model.")
                print(f"[Rysera AI] Model ready in {time.monotonic() - started:.1f}s", flush=True)
            except Exception:
                print("[Rysera AI] Model startup failed. See the extraction notice for details.", flush=True)
                _stop()
                raise
        try:
            yield _base_url
        finally:
            _stop()
