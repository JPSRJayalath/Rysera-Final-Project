"""Authentication system for Rysera Admin.

Handles user registration, login, password management, and admin permissions.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ADMIN_DIR = DATA_DIR / "admin"
USERS_FILE = ADMIN_DIR / "users.json"
SESSION_FILE = ADMIN_DIR / "session.json"

# Ensure directories exist
ADMIN_DIR.mkdir(parents=True, exist_ok=True)


def _hash_password(password: str, salt: Optional[str] = None) -> tuple[str, str]:
    """Hash a password with a salt. Returns (salt, hash)."""
    if salt is None:
        salt = hashlib.sha256(os.urandom(16)).hexdigest()[:16]
    pwd_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100000,
    )
    return salt, pwd_hash.hex()


def _verify_password(password: str, salt: str, stored_hash: str) -> bool:
    """Verify a password against stored salt and hash."""
    pwd_hash = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100000,
    )
    return hmac.compare_digest(pwd_hash.hex(), stored_hash)


def _load_users() -> dict:
    """Load users from JSON file."""
    if USERS_FILE.exists():
        try:
            with open(USERS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def _save_users(users: dict) -> None:
    """Save users to JSON file."""
    USERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


def init_admin() -> None:
    """Initialize the admin data directory."""
    ADMIN_DIR.mkdir(parents=True, exist_ok=True)


def authenticate(username: str, password: str) -> Optional[dict]:
    """Authenticate a user. Returns user dict if successful, None otherwise."""
    username = username.strip()
    if not username or not password:
        return None
    users = _load_users()
    if username not in users:
        return None
    user = users[username]
    if not user.get("is_active", True):
        return None
    if _verify_password(password, user["salt"], user["password_hash"]):
        # Update last login
        user["last_login"] = datetime.now(timezone.utc).isoformat()
        _save_users(users)
        return user
    return None


def register_user(username: str, password: str, role: str = "user") -> bool:
    """Register a new user. Returns True if successful."""
    username = username.strip()
    if not username or len(username) > 64:
        return False
    if len(password) < 8:
        return False
    users = _load_users()
    if username in users:
        return False
    salt, pwd_hash = _hash_password(password)
    users[username] = {
        "username": username,
        "salt": salt,
        "password_hash": pwd_hash,
        "role": role,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "last_login": None,
        "is_active": True,
    }
    _save_users(users)
    return True


def change_password(username: str, old_password: str, new_password: str) -> bool:
    """Change user password. Returns True if successful."""
    username = username.strip()
    if len(new_password) < 8:
        return False
    users = _load_users()
    if username not in users:
        return False
    user = users[username]
    if not _verify_password(old_password, user["salt"], user["password_hash"]):
        return False
    salt, pwd_hash = _hash_password(new_password)
    user["salt"] = salt
    user["password_hash"] = pwd_hash
    _save_users(users)
    return True


def get_user(username: str) -> Optional[dict]:
    """Get user info by username."""
    users = _load_users()
    return users.get(username)


def list_users() -> list:
    """List all users (without sensitive data)."""
    users = _load_users()
    result = []
    for uname, u in users.items():
        result.append({
            "username": u["username"],
            "role": u["role"],
            "created_at": u.get("created_at", ""),
            "last_login": u.get("last_login"),
            "is_active": u.get("is_active", True),
        })
    return result


def is_admin(username: str) -> bool:
    """Check if user has admin role."""
    user = get_user(username)
    return user is not None and user.get("role") == "admin"


def save_session(username: str) -> None:
    """Save current session."""
    SESSION_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(SESSION_FILE, "w", encoding="utf-8") as f:
        json.dump({"username": username, "logged_in_at": datetime.now(timezone.utc).isoformat()}, f)


def clear_session() -> None:
    """Clear current session."""
    if SESSION_FILE.exists():
        SESSION_FILE.unlink()


def get_current_user() -> Optional[str]:
    """Get current logged-in username from session."""
    if SESSION_FILE.exists():
        try:
            with open(SESSION_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                username = data.get("username")
                if not isinstance(username, str):
                    return None
                user = get_user(username)
                if user is not None and user.get("is_active", True):
                    return username
        except Exception:
            pass
    return None
