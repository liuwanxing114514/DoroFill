"""User data and resource path layout for SQLite persistence."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from dorofill.paths import resolve_install_root


def is_frozen_runtime() -> bool:
    return bool(getattr(sys, "frozen", False))


def _default_local_app_data() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "DoroFill"
    xdg = os.environ.get("XDG_DATA_HOME")
    if xdg:
        return Path(xdg) / "DoroFill"
    return Path.home() / ".local" / "share" / "DoroFill"


@dataclass(frozen=True, slots=True)
class UserDataPaths:
    """Writable user root for DBs/cache/logs/history (not model weights)."""

    root: Path
    user_db: Path
    cache_db: Path
    backups: Path
    cache_dir: Path
    logs: Path
    libraries: Path
    history: Path
    thumbnails: Path

    def ensure_dirs(self) -> None:
        # Do not create models/ here — weights stay under library_roots.
        for path in (
            self.root,
            self.backups,
            self.cache_dir,
            self.logs,
            self.libraries,
            self.history,
            self.thumbnails,
        ):
            path.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True, slots=True)
class BuiltinPaths:
    """Read-only install / resource locations."""

    install_root: Path
    builtin_db: Path
    characters_source: Path
    resources_root: Path


def resolve_user_data_paths(
    explicit: str | Path | None = None,
    *,
    portable_root: Path | None = None,
) -> UserDataPaths:
    """Resolve user data root.

    Priority: explicit → portable_root/DoroFillData → %LOCALAPPDATA%/DoroFill.
    """
    if explicit is not None:
        root = Path(explicit).expanduser().resolve()
    elif portable_root is not None:
        root = (Path(portable_root) / "DoroFillData").resolve()
    else:
        root = _default_local_app_data().resolve()
    return UserDataPaths(
        root=root,
        user_db=root / "user.db",
        cache_db=root / "cache.db",
        backups=root / "backups",
        cache_dir=root / "cache",
        logs=root / "logs",
        libraries=root / "libraries",
        history=root / "history",
        thumbnails=root / "thumbnails",
    )


def resolve_builtin_paths(
    install_root: str | Path | None = None,
    *,
    repo_characters: Path | None = None,
) -> BuiltinPaths:
    root = resolve_install_root(install_root)
    resources = root / "resources"
    builtin_db = resources / "builtin.db"
    if not builtin_db.is_file():
        pkg_res = Path(__file__).resolve().parents[1] / "_resources"
        alt = pkg_res / "builtin.db"
        if alt.is_file() or not resources.is_dir():
            resources = pkg_res
            builtin_db = alt
    characters = repo_characters
    if characters is None:
        candidate = root / "characters"
        if candidate.is_dir():
            characters = candidate
        else:
            characters = resources / "characters"
    return BuiltinPaths(
        install_root=root,
        builtin_db=builtin_db,
        characters_source=characters,
        resources_root=resources,
    )


def allow_dev_builtin_seed(*, frozen: bool | None = None, release: bool = False) -> bool:
    """Dev may build builtin.db from JSON; frozen/release must use prebuilt file."""
    if release:
        return False
    if frozen is None:
        frozen = is_frozen_runtime()
    return not frozen
