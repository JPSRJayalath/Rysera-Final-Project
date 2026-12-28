import tempfile
import unittest
from pathlib import Path

import src.auth as auth


class AuthTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.admin_dir = Path(self.temp_dir.name)
        auth.ADMIN_DIR = self.admin_dir
        auth.USERS_FILE = self.admin_dir / "users.json"
        auth.SESSION_FILE = self.admin_dir / "session.json"

    def tearDown(self):
        auth.ADMIN_DIR = auth.PROJECT_ROOT / "data" / "admin"
        auth.USERS_FILE = auth.ADMIN_DIR / "users.json"
        auth.SESSION_FILE = auth.ADMIN_DIR / "session.json"
        self.temp_dir.cleanup()

    def test_register_and_authenticate(self):
        self.assertTrue(auth.register_user("  admin  ", "securepass", "admin"))
        self.assertIsNotNone(auth.authenticate("admin", "securepass"))
        self.assertIsNone(auth.authenticate("admin", "wrongpass"))

    def test_password_must_be_at_least_eight_characters(self):
        self.assertFalse(auth.register_user("admin", "short", "admin"))
        self.assertFalse(auth.USERS_FILE.exists())

    def test_stale_session_is_not_returned(self):
        auth.save_session("removed-user")
        self.assertIsNone(auth.get_current_user())


if __name__ == "__main__":
    unittest.main()
