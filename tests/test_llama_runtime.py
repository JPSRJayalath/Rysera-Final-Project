import unittest
from unittest.mock import patch

from src.llama_runtime import LLAMA_MODELS, llama_server


class LlamaRuntimeTests(unittest.TestCase):
    @patch("src.llama_runtime._available_port", return_value=12345)
    @patch("src.llama_runtime.requests.get")
    @patch("src.llama_runtime.subprocess.Popen")
    def test_server_stops_as_soon_as_request_finishes(
        self, popen, get, available_port
    ):
        process = popen.return_value
        process.poll.return_value = None
        get.return_value.status_code = 200

        with llama_server(LLAMA_MODELS[0]) as base_url:
            self.assertEqual(base_url, "http://127.0.0.1:12345")
            process.terminate.assert_not_called()

        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=10)

    @patch("src.llama_runtime._available_port", return_value=12345)
    @patch("src.llama_runtime.requests.get")
    @patch("src.llama_runtime.subprocess.Popen")
    def test_server_stops_if_request_raises(self, popen, get, available_port):
        process = popen.return_value
        process.poll.return_value = None
        get.return_value.status_code = 200

        with self.assertRaises(RuntimeError):
            with llama_server(LLAMA_MODELS[0]):
                raise RuntimeError("request failed")

        process.terminate.assert_called_once()
        process.wait.assert_called_once_with(timeout=10)


if __name__ == "__main__":
    unittest.main()
