"""SQLite storage for sessions, extracted fields, feedback log, and search."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "invoce.db"


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Create tables if they don't exist."""
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT UNIQUE NOT NULL,
                filename TEXT,
                file_path TEXT,
                status TEXT DEFAULT 'Pending',
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                is_cached INTEGER DEFAULT 0
            );

            CREATE TABLE IF NOT EXISTS fields (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                field_name TEXT NOT NULL,
                field_value TEXT,
                confidence REAL,
                is_corrected INTEGER DEFAULT 0,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS feedback_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                field_name TEXT NOT NULL,
                old_value TEXT,
                new_value TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS handwriting_reviews (
                session_id TEXT PRIMARY KEY,
                original_text TEXT NOT NULL,
                reviewed_text TEXT,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS line_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                line_no TEXT,
                product TEXT,
                price TEXT,
                qty TEXT,
                amount TEXT,
                FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_sessions_session_id ON sessions(session_id);
            CREATE INDEX IF NOT EXISTS idx_fields_session ON fields(session_id);
            CREATE INDEX IF NOT EXISTS idx_sessions_status ON sessions(status);
            CREATE INDEX IF NOT EXISTS idx_sessions_created ON sessions(created_at);
            CREATE INDEX IF NOT EXISTS idx_line_items_session ON line_items(session_id);
            """
        )
        # Migration: add is_cached column for existing databases
        try:
            conn.execute("ALTER TABLE sessions ADD COLUMN is_cached INTEGER DEFAULT 0")
        except sqlite3.OperationalError:
            pass  # Column already exists
        conn.commit()
    finally:
        conn.close()


def create_session(
    session_id: str,
    filename: str,
    file_path: str,
    db_path: str | Path = DEFAULT_DB_PATH,
    is_cached: int = 0,
) -> None:
    conn = get_connection(db_path)
    try:
        now = datetime.now(timezone.utc).isoformat()
        conn.execute(
            "INSERT INTO sessions (session_id, filename, file_path, status, created_at, updated_at, is_cached) "
            "VALUES (?, ?, ?, 'Pending', ?, ?, ?)",
            (session_id, filename, file_path, now, now, is_cached),
        )
        conn.commit()
    finally:
        conn.close()


def save_fields(
    session_id: str,
    fields: Dict[str, str],
    confidences: Optional[Dict[str, float]] = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    confidences = confidences or {}
    conn = get_connection(db_path)
    try:
        conn.execute("DELETE FROM fields WHERE session_id = ?", (session_id,))
        for name, value in fields.items():
            conn.execute(
                "INSERT INTO fields (session_id, field_name, field_value, confidence, is_corrected) "
                "VALUES (?, ?, ?, ?, 0)",
                (session_id, name, value, confidences.get(name)),
            )
        conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
            (datetime.now(timezone.utc).isoformat(), session_id),
        )
        conn.commit()
    finally:
        conn.close()


def get_session(session_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> Optional[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT * FROM sessions WHERE session_id = ?", (session_id,)
        ).fetchone()
        if not row:
            return None
        fields = conn.execute(
            "SELECT field_name, field_value, confidence, is_corrected FROM fields "
            "WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
        return {
            "id": row["id"],
            "session_id": row["session_id"],
            "filename": row["filename"],
            "file_path": row["file_path"],
            "status": row["status"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "is_cached": bool(row["is_cached"]),
            "fields": [
                {
                    "name": f["field_name"],
                    "value": f["field_value"],
                    "confidence": f["confidence"],
                    "is_corrected": bool(f["is_corrected"]),
                }
                for f in fields
            ],
        }
    finally:
        conn.close()


def update_field(
    session_id: str,
    field_name: str,
    new_value: str,
    old_value: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            "UPDATE fields SET field_value = ?, is_corrected = 1 "
            "WHERE session_id = ? AND field_name = ?",
            (new_value, session_id, field_name),
        )
        conn.execute(
            "INSERT INTO feedback_log (session_id, field_name, old_value, new_value, created_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (session_id, field_name, old_value, new_value, datetime.now(timezone.utc).isoformat()),
        )
        conn.execute(
            "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
            (datetime.now(timezone.utc).isoformat(), session_id),
        )
        conn.commit()
    finally:
        conn.close()


def set_status(session_id: str, status: str, db_path: str | Path = DEFAULT_DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            "UPDATE sessions SET status = ?, updated_at = ? WHERE session_id = ?",
            (status, datetime.now(timezone.utc).isoformat(), session_id),
        )
        conn.commit()
    finally:
        conn.close()


def list_sessions(
    db_path: str | Path = DEFAULT_DB_PATH,
    search: str | None = None,
    status: str | None = None,
    limit: int = 100,
    offset: int = 0,
) -> List[Dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        query = "SELECT * FROM sessions WHERE 1=1"
        params: List[Any] = []
        if search:
            query += " AND (session_id LIKE ? OR filename LIKE ?)"
            like = f"%{search}%"
            params.extend([like, like])
        if status:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        rows = conn.execute(query, params).fetchall()
        return [
            {
                "id": r["id"],
                "session_id": r["session_id"],
                "filename": r["filename"],
                "file_path": r["file_path"],
                "status": r["status"],
                "created_at": r["created_at"],
                "updated_at": r["updated_at"],
                "is_cached": bool(r["is_cached"]),
            }
            for r in rows
        ]
    finally:
        conn.close()


def count_sessions(
    db_path: str | Path = DEFAULT_DB_PATH,
    search: str | None = None,
    status: str | None = None,
) -> int:
    conn = get_connection(db_path)
    try:
        query = "SELECT COUNT(*) AS c FROM sessions WHERE 1=1"
        params: List[Any] = []
        if search:
            query += " AND (session_id LIKE ? OR filename LIKE ?)"
            like = f"%{search}%"
            params.extend([like, like])
        if status:
            query += " AND status = ?"
            params.append(status)
        row = conn.execute(query, params).fetchone()
        return row["c"]
    finally:
        conn.close()


def delete_session(session_id: str, db_path: str | Path = DEFAULT_DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        conn.commit()
    finally:
        conn.close()

def save_handwriting_detection(session_id: str, filename: str, file_path: str,
                               original_text: str, reviewed_text: str | None = None,
                               db_path: str | Path = DEFAULT_DB_PATH) -> None:
    """Automatically persist handwriting and subsequent review in the project database."""
    now = datetime.now(timezone.utc).isoformat()
    conn = get_connection(db_path)
    try:
        with conn:
            conn.execute(
                "INSERT INTO sessions (session_id, filename, file_path, status, created_at, updated_at) "
                "VALUES (?, ?, ?, 'Pending', ?, ?) ON CONFLICT(session_id) DO UPDATE SET updated_at=excluded.updated_at",
                (session_id, filename, file_path, now, now),
            )
            conn.execute(
                "INSERT INTO handwriting_reviews (session_id, original_text, reviewed_text, updated_at) "
                "VALUES (?, ?, ?, ?) ON CONFLICT(session_id) DO UPDATE SET "
                "reviewed_text=COALESCE(excluded.reviewed_text, handwriting_reviews.reviewed_text), "
                "updated_at=excluded.updated_at",
                (session_id, original_text, reviewed_text, now),
            )
            conn.execute("DELETE FROM fields WHERE session_id=? AND field_name='notes'", (session_id,))
            conn.execute(
                "INSERT INTO fields (session_id, field_name, field_value, confidence) VALUES (?, 'notes', ?, 0)",
                (session_id, reviewed_text if reviewed_text is not None else original_text),
            )
    finally:
        conn.close()


def save_line_items(
    session_id: str,
    items: list[dict],
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """Save line items for a session, replacing any existing items."""
    conn = get_connection(db_path)
    try:
        conn.execute("DELETE FROM line_items WHERE session_id = ?", (session_id,))
        for item in items:
            conn.execute(
                "INSERT INTO line_items (session_id, line_no, product, price, qty, amount) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    item.get("line_no", ""),
                    item.get("product", ""),
                    item.get("price", ""),
                    item.get("qty", ""),
                    item.get("amount", ""),
                ),
            )
        conn.commit()
    finally:
        conn.close()


def get_line_items(
    session_id: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict]:
    """Return line items for a session as a list of dicts."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            "SELECT line_no, product, price, qty, amount FROM line_items "
            "WHERE session_id = ? ORDER BY id",
            (session_id,),
        ).fetchall()
        return [
            {
                "line_no": r["line_no"] or "",
                "product": r["product"] or "",
                "price": r["price"] or "",
                "qty": r["qty"] or "",
                "amount": r["amount"] or "",
            }
            for r in rows
        ]
    finally:
        conn.close()
