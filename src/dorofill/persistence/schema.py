"""Apply schema migrations idempotently."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

from dorofill.persistence.connection import (
    DatabaseKind,
    SchemaTooNewError,
    backup_database,
    connect,
    execute_script,
    get_user_version,
    guard_schema_version,
    set_user_version,
)
from dorofill.persistence.migrations import (
    BUILTIN_SCHEMA_VERSION,
    BUILTIN_V1_SQL,
    CACHE_SCHEMA_VERSION,
    CACHE_V1_SQL,
    USER_SCHEMA_VERSION,
    USER_V1_SQL,
)
from dorofill.persistence.timeutil import utc_now_iso

LOGGER = logging.getLogger(__name__)

APP_VERSION = "0.6.5"


def _record_migration(conn: sqlite3.Connection, version: int) -> None:
    conn.execute(
        "INSERT OR IGNORE INTO schema_migrations (version, applied_at, app_version) "
        "VALUES (?, ?, ?)",
        (version, utc_now_iso(), APP_VERSION),
    )


def migrate_user_db(path: Path, *, backup_dir: Path | None = None) -> int:
    """Migrate user.db; backup before upgrade when file exists and version < target."""
    path = Path(path)
    supported = USER_SCHEMA_VERSION
    if path.is_file():
        with connect(path, kind=DatabaseKind.USER, writable=False) as probe:
            current = get_user_version(probe)
        if current > supported:
            raise SchemaTooNewError(
                f"user.db schema {current} > supported {supported}"
            )
        if current < supported and backup_dir is not None:
            stamp = utc_now_iso().replace(":", "")
            dest = Path(backup_dir) / f"user-pre-migrate-{stamp}.db"
            backup_database(path, dest)
            LOGGER.info("backed up user.db to %s", dest)

    conn = connect(path, kind=DatabaseKind.USER, writable=True)
    try:
        current = guard_schema_version(conn, supported=supported, allow_write=True)
        if current < 1:
            execute_script(conn, USER_V1_SQL)
            _record_migration(conn, 1)
            set_user_version(conn, 1)
            current = 1
        conn.commit()
        return current
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def migrate_cache_db(path: Path) -> int:
    path = Path(path)
    supported = CACHE_SCHEMA_VERSION
    if path.is_file():
        try:
            with connect(path, kind=DatabaseKind.CACHE, writable=False) as probe:
                current = get_user_version(probe)
            if current > supported:
                # Cache is disposable — recreate
                path.unlink(missing_ok=True)
        except Exception:
            path.unlink(missing_ok=True)

    conn = connect(path, kind=DatabaseKind.CACHE, writable=True)
    try:
        current = get_user_version(conn)
        if current < 1:
            execute_script(conn, CACHE_V1_SQL)
            _record_migration(conn, 1)
            set_user_version(conn, 1)
            current = 1
        conn.commit()
        return current
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_builtin_db(path: Path) -> sqlite3.Connection:
    """Create writable builtin.db for seeding (build-time only)."""
    path = Path(path)
    if path.is_file():
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.execute("PRAGMA foreign_keys = ON")
    execute_script(conn, BUILTIN_V1_SQL)
    _record_migration(conn, 1)
    set_user_version(conn, BUILTIN_SCHEMA_VERSION)
    conn.commit()
    return conn


def verify_builtin_db(path: Path) -> int:
    """Open builtin read-only and return schema version."""
    with connect(path, kind=DatabaseKind.BUILTIN) as conn:
        version = get_user_version(conn)
        if version > BUILTIN_SCHEMA_VERSION:
            raise SchemaTooNewError(
                f"builtin.db schema {version} > supported {BUILTIN_SCHEMA_VERSION}"
            )
        if version < 1:
            raise RuntimeError(f"builtin.db is empty or unmigrated: {path}")
        return version
