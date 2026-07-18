"""app_settings in user.db (replaces runtime_settings.json as primary)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from dorofill.persistence.connection import DatabaseKind, connection
from dorofill.persistence.timeutil import utc_now_iso
from dorofill.runtime.config_migration import strip_comfy_fields_for_save


def load_settings(user_db: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    with connection(user_db, kind=DatabaseKind.USER, writable=False) as conn:
        rows = conn.execute("SELECT key, value_json FROM app_settings").fetchall()
        for row in rows:
            try:
                out[str(row["key"])] = json.loads(row["value_json"])
            except json.JSONDecodeError:
                out[str(row["key"])] = row["value_json"]
    return out


def merge_settings(
    user_db: Path,
    updates: dict[str, Any],
    *,
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    with connection(user_db, kind=DatabaseKind.USER, writable=True) as conn:
        current = _load_conn(conn)
        if defaults:
            for key, value in defaults.items():
                current.setdefault(key, value)
        current.update(updates)
        cleaned = strip_comfy_fields_for_save(current)
        now = utc_now_iso()
        for key, value in cleaned.items():
            conn.execute(
                """
                INSERT INTO app_settings (key, value_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                  value_json=excluded.value_json,
                  updated_at=excluded.updated_at
                """,
                (key, json.dumps(value, ensure_ascii=False), now),
            )
        return cleaned


def _load_conn(conn: sqlite3.Connection) -> dict[str, Any]:
    out: dict[str, Any] = {}
    rows = conn.execute("SELECT key, value_json FROM app_settings").fetchall()
    for row in rows:
        try:
            out[str(row["key"])] = json.loads(row["value_json"])
        except json.JSONDecodeError:
            out[str(row["key"])] = row["value_json"]
    return out


def import_runtime_settings_json(user_db: Path, json_path: Path) -> int:
    """One-time idempotent import from legacy runtime_settings.json."""
    if not json_path.is_file():
        return 0
    try:
        data = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0
    if not isinstance(data, dict):
        return 0
    current = load_settings(user_db)
    # Only fill missing keys (idempotent, do not clobber newer DB values)
    missing = {k: v for k, v in data.items() if k not in current}
    if not missing:
        return 0
    merge_settings(user_db, missing)
    return len(missing)
