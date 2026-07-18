"""SQLite connection factory: PRAGMA, short-lived connections, Backup API."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Any

DEFAULT_BUSY_TIMEOUT_MS = 5000


class DatabaseKind(str, Enum):
    BUILTIN = "builtin"
    USER = "user"
    CACHE = "cache"


class SchemaTooNewError(RuntimeError):
    """Opened DB user_version is newer than this app supports; refuse writes."""


class DatabaseOpenError(RuntimeError):
    """Failed to open or validate a database file."""


def _apply_pragmas(conn: sqlite3.Connection, *, writable: bool) -> None:
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute(f"PRAGMA busy_timeout = {DEFAULT_BUSY_TIMEOUT_MS}")
    if writable:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
    conn.row_factory = sqlite3.Row


def connect(
    path: Path,
    *,
    kind: DatabaseKind,
    writable: bool | None = None,
) -> sqlite3.Connection:
    """Open a connection. builtin is always read-only URI."""
    path = Path(path)
    if kind is DatabaseKind.BUILTIN:
        writable = False
    elif writable is None:
        writable = True

    if kind is DatabaseKind.BUILTIN:
        uri = path.resolve().as_uri() + "?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        except sqlite3.Error as exc:
            raise DatabaseOpenError(f"cannot open builtin.db: {exc}") from exc
        _apply_pragmas(conn, writable=False)
        return conn

    if not writable:
        uri = path.resolve().as_uri() + "?mode=ro"
        try:
            conn = sqlite3.connect(uri, uri=True, check_same_thread=False)
        except sqlite3.Error as exc:
            raise DatabaseOpenError(f"cannot open {path.name}: {exc}") from exc
        _apply_pragmas(conn, writable=False)
        return conn

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        conn = sqlite3.connect(str(path), check_same_thread=False)
    except sqlite3.Error as exc:
        raise DatabaseOpenError(f"cannot open {path.name}: {exc}") from exc
    _apply_pragmas(conn, writable=True)
    return conn


@contextmanager
def connection(
    path: Path,
    *,
    kind: DatabaseKind,
    writable: bool | None = None,
) -> Iterator[sqlite3.Connection]:
    """Short-lived connection context (preferred over long-lived sharing)."""
    conn = connect(path, kind=kind, writable=writable)
    try:
        yield conn
        if writable is not False and kind is not DatabaseKind.BUILTIN:
            conn.commit()
    except Exception:
        if writable is not False and kind is not DatabaseKind.BUILTIN:
            conn.rollback()
        raise
    finally:
        conn.close()


class ThreadLocalConnectionFactory:
    """Optional thread-local cache; never share one connection across threads."""

    def __init__(
        self,
        path: Path,
        *,
        kind: DatabaseKind,
        writable: bool = True,
    ) -> None:
        self.path = Path(path)
        self.kind = kind
        self.writable = writable
        self._local = threading.local()

    def get(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = connect(self.path, kind=self.kind, writable=self.writable)
            self._local.conn = conn
        return conn

    def close_thread(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None


def get_user_version(conn: sqlite3.Connection) -> int:
    row = conn.execute("PRAGMA user_version").fetchone()
    return int(row[0]) if row else 0


def set_user_version(conn: sqlite3.Connection, version: int) -> None:
    conn.execute(f"PRAGMA user_version = {int(version)}")


def guard_schema_version(
    conn: sqlite3.Connection,
    *,
    supported: int,
    allow_write: bool,
) -> int:
    """Refuse writes when DB is newer than this binary."""
    current = get_user_version(conn)
    if current > supported:
        if allow_write:
            raise SchemaTooNewError(
                f"database schema version {current} is newer than "
                f"supported {supported}; refusing writes"
            )
    return current


def backup_database(source: Path, dest: Path) -> None:
    """Online-safe backup via sqlite3 backup API (WAL-safe)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    src_conn = connect(source, kind=DatabaseKind.USER, writable=False)
    try:
        dst_conn = sqlite3.connect(str(dest))
        try:
            src_conn.backup(dst_conn)
            dst_conn.commit()
        finally:
            dst_conn.close()
    finally:
        src_conn.close()


def execute_script(conn: sqlite3.Connection, sql: str) -> None:
    """Run declarative DDL/DML only (caller supplies static migration SQL)."""
    conn.executescript(sql)


def rows_as_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]
