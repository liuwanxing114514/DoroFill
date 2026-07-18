"""library_roots helpers — locate model directories without moving assets."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from dorofill.persistence.connection import DatabaseKind, connection
from dorofill.persistence.timeutil import utc_now_iso


def list_library_roots(user_db: Path) -> list[Path]:
    if not Path(user_db).is_file():
        return []
    with connection(user_db, kind=DatabaseKind.USER, writable=False) as conn:
        rows = conn.execute(
            """
            SELECT root_path_abs FROM library_roots
            ORDER BY is_default DESC, updated_at DESC
            """
        ).fetchall()
        out: list[Path] = []
        for row in rows:
            p = Path(str(row["root_path_abs"]))
            if p.is_dir():
                out.append(p.resolve())
        return out


def ensure_default_library_root(
    user_db: Path,
    *,
    candidates: list[Path],
) -> Path | None:
    """Register first existing candidate as default library root (no file moves)."""
    existing = list_library_roots(user_db)
    if existing:
        return existing[0]
    chosen: Path | None = None
    for cand in candidates:
        c = Path(cand)
        if c.is_dir():
            chosen = c.resolve()
            break
    if chosen is None:
        return None
    now = utc_now_iso()
    with connection(user_db, kind=DatabaseKind.USER, writable=True) as conn:
        _upsert_root(conn, chosen, label="default", is_default=True, now=now)
    return chosen


def _upsert_root(
    conn: sqlite3.Connection,
    root: Path,
    *,
    label: str,
    is_default: bool,
    now: str,
) -> None:
    root_id = "default" if is_default else root.name
    conn.execute(
        """
        INSERT INTO library_roots (
          root_id, label, root_path_abs, is_default, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        ON CONFLICT(root_id) DO UPDATE SET
          root_path_abs=excluded.root_path_abs,
          is_default=excluded.is_default,
          updated_at=excluded.updated_at
        """,
        (root_id, label, str(root), int(is_default), now, now),
    )


def models_loras_dirs(library_roots: list[Path]) -> list[Path]:
    dirs: list[Path] = []
    for root in library_roots:
        for candidate in (
            root / "loras",
            root / "models" / "loras",
            root,
        ):
            if candidate.is_dir():
                dirs.append(candidate)
    return dirs
