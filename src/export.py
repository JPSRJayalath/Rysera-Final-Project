"""Export sessions to CSV, Excel (.xlsx), and JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

EXPORT_DIR = Path(__file__).resolve().parent.parent / "data" / "exports"


def ensure_export_dir() -> Path:
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    return EXPORT_DIR


def sessions_to_dataframe(sessions: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for s in sessions:
        base = {
            "session_id": s["session_id"],
            "filename": s["filename"],
            "source_db": s.get("source_db", ""),
            "status": s["status"],
            "created_at": s["created_at"],
            "updated_at": s["updated_at"],
        }
        for f in s.get("fields", []):
            row = dict(base)
            row[f["name"]] = f["value"]
            row[f"{f['name']}_confidence"] = f["confidence"]
            row[f"{f['name']}_corrected"] = f["is_corrected"]
            rows.append(row)
        # Also include line items as separate rows
        for item in s.get("line_items", []):
            row = dict(base)
            row["line_no"] = item.get("line_no", "")
            row["product"] = item.get("product", "")
            row["price"] = item.get("price", "")
            row["qty"] = item.get("qty", "")
            row["amount"] = item.get("amount", "")
            rows.append(row)
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows)


def to_csv(sessions: list[dict[str, Any]], filename: str | None = None) -> str:
    ensure_export_dir()
    filename = filename or "sessions_export.csv"
    path = EXPORT_DIR / filename
    df = sessions_to_dataframe(sessions)
    df.to_csv(path, index=False)
    return str(path)


def to_excel(sessions: list[dict[str, Any]], filename: str | None = None) -> str:
    ensure_export_dir()
    filename = filename or "sessions_export.xlsx"
    path = EXPORT_DIR / filename
    df = sessions_to_dataframe(sessions)
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Sessions")
    return str(path)


def to_json(sessions: list[dict[str, Any]], filename: str | None = None) -> str:
    ensure_export_dir()
    filename = filename or "sessions_export.json"
    path = EXPORT_DIR / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(sessions, f, indent=2, ensure_ascii=False)
    return str(path)
