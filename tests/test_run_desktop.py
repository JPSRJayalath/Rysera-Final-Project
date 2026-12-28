import sys
import os
import signal
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import run_desktop


class DesktopSessionTests(unittest.TestCase):
    def test_admin_session_is_cleared_at_startup_and_window_close(self):
        events = []
        with (
            patch(
                "run_desktop.clear_session",
                side_effect=lambda: events.append("locked"),
            ),
            patch("run_desktop.atexit.register"),
            patch("run_desktop.find_free_port", return_value=8501),
            patch("run_desktop.start_streamlit", return_value=(None, None, None)),
            patch("run_desktop.wait_for_server", return_value=True),
            patch("run_desktop.configure_macos_camera_access"),
            patch("run_desktop.webview.create_window"),
            patch(
                "run_desktop.webview.start",
                side_effect=lambda: events.append("window_closed"),
            ),
            patch("run_desktop.stop_streamlit"),
        ):
            run_desktop.main()

        self.assertEqual(events, ["locked", "window_closed", "locked"])

    @unittest.skipUnless(sys.platform == "darwin", "macOS camera settings are platform-specific")
    def test_camera_usage_description_is_configured_for_macos(self):
        info = {}
        bundle = SimpleNamespace(
            localizedInfoDictionary=lambda: None,
            infoDictionary=lambda: info,
        )
        foundation = ModuleType("Foundation")
        foundation.NSBundle = SimpleNamespace(mainBundle=lambda: bundle)

        with patch.dict(sys.modules, {"Foundation": foundation}):
            run_desktop.configure_macos_camera_access()

        self.assertIn("camera", info["NSCameraUsageDescription"].lower())

    @unittest.skipUnless(os.name == "posix", "process groups are POSIX-specific")
    def test_stopping_streamlit_terminates_its_camera_worker_process_group(self):
        process = Mock()
        process.pid = 1234
        process.poll.return_value = None
        log = Mock()
        output_thread = Mock()

        with patch("run_desktop.os.killpg") as kill_group:
            run_desktop.stop_streamlit(process, log, output_thread)

        kill_group.assert_called_once_with(process.pid, signal.SIGTERM)
        process.wait.assert_called_once_with(timeout=5)
        output_thread.join.assert_called_once_with()
        log.close.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
