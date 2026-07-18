"""SQLite configuration persistence (builtin / user / cache)."""

from __future__ import annotations

from dorofill.persistence.bootstrap import PersistenceRuntime, bootstrap_persistence
from dorofill.persistence.paths import UserDataPaths, resolve_user_data_paths
from dorofill.persistence.resolver import ConfigResolver

__all__ = [
    "ConfigResolver",
    "PersistenceRuntime",
    "UserDataPaths",
    "bootstrap_persistence",
    "resolve_user_data_paths",
]
