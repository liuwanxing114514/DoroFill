"""Boot persistence: migrate DBs, safe mode, build ConfigResolver snapshot."""

from __future__ import annotations

import logging
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

from dorofill.persistence.connection import (
    DatabaseOpenError,
    SchemaTooNewError,
    backup_database,
)
from dorofill.persistence.library_roots import ensure_default_library_root
from dorofill.persistence.paths import (
    BuiltinPaths,
    UserDataPaths,
    allow_dev_builtin_seed,
    is_frozen_runtime,
    resolve_builtin_paths,
    resolve_user_data_paths,
)
from dorofill.persistence.resolver import ConfigResolver, ResolvedConfigSnapshot
from dorofill.persistence.schema import (
    migrate_cache_db,
    migrate_user_db,
    verify_builtin_db,
)
from dorofill.persistence.settings_repo import import_runtime_settings_json
from dorofill.persistence.timeutil import utc_now_iso
from dorofill.registry import CharacterRegistry

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class PersistenceRuntime:
    user_paths: UserDataPaths
    builtin_paths: BuiltinPaths
    resolver: ConfigResolver
    snapshot: ResolvedConfigSnapshot
    registry: CharacterRegistry
    safe_mode: bool = False
    safe_mode_message: str = ""
    memory_settings: dict = field(default_factory=dict)
    library_roots: list[Path] = field(default_factory=list)
    models_data_root: Path | None = None

    @property
    def user_db_writable(self) -> bool:
        return not self.safe_mode


class BuiltinDatabaseMissingError(RuntimeError):
    """Release/frozen runtime requires a prebuilt builtin.db."""


def ensure_builtin_db_available(
    builtin_paths: BuiltinPaths,
    *,
    allow_seed: bool,
    force_seed: bool = False,
) -> Path:
    """Ensure builtin.db exists.

    - Dev (allow_seed=True): may seed from characters JSON into a writable path.
    - Release/frozen (allow_seed=False): never write; require prebuilt resources/builtin.db.
    """
    db = builtin_paths.builtin_db
    if db.is_file() and not force_seed:
        try:
            verify_builtin_db(db)
            return db
        except Exception as exc:
            if not allow_seed:
                raise BuiltinDatabaseMissingError(
                    f"builtin.db invalid and cannot be rebuilt in release: {exc}"
                ) from exc
    if not allow_seed:
        raise BuiltinDatabaseMissingError(
            f"builtin.db missing at {db}; release builds must ship a prebuilt database"
        )

    # Dev-only: seed next to repo resources (writable), never under Program Files.
    from dorofill.persistence.seed_builtin import seed_builtin_db

    db.parent.mkdir(parents=True, exist_ok=True)
    seed_builtin_db(
        db,
        characters_root=builtin_paths.characters_source,
        content_version=utc_now_iso(),
    )
    LOGGER.info("dev-seeded builtin.db at %s", db)
    return db


def bootstrap_persistence(
    *,
    user_data: str | Path | None = None,
    install_root: str | Path | None = None,
    characters_source: Path | None = None,
    legacy_data_root: Path | None = None,
    portable: bool = False,
    release: bool | None = None,
    library_root_candidates: list[Path] | None = None,
) -> PersistenceRuntime:
    if release is None:
        release = is_frozen_runtime() or bool(install_root and getattr(sys, "frozen", False))
    # Explicit install-root frozen builds are release; plain install_root in tests is not.
    if is_frozen_runtime():
        release = True

    builtin_paths = resolve_builtin_paths(
        install_root, repo_characters=characters_source
    )
    if portable and install_root is not None:
        user_paths = resolve_user_data_paths(
            user_data, portable_root=Path(install_root)
        )
    else:
        user_paths = resolve_user_data_paths(user_data)
    user_paths.ensure_dirs()

    allow_seed = allow_dev_builtin_seed(release=release)
    safe_mode = False
    safe_msg = ""

    try:
        ensure_builtin_db_available(builtin_paths, allow_seed=allow_seed)
    except BuiltinDatabaseMissingError as exc:
        safe_mode = True
        safe_msg = str(exc)
        LOGGER.error("%s", exc)

    try:
        migrate_user_db(user_paths.user_db, backup_dir=user_paths.backups)
    except SchemaTooNewError as exc:
        safe_mode = True
        safe_msg = safe_msg or str(exc)
        LOGGER.error("user.db schema too new: %s", exc)
    except Exception as exc:
        safe_mode = True
        safe_msg = safe_msg or f"user.db migrate/open failed: {exc}"
        LOGGER.exception("user.db unavailable; entering safe mode")
        if user_paths.user_db.is_file():
            stamp = utc_now_iso().replace(":", "")
            dest = user_paths.backups / f"user-damaged-{stamp}.db"
            try:
                backup_database(user_paths.user_db, dest)
            except Exception:
                try:
                    shutil.copy2(user_paths.user_db, dest)
                except OSError:
                    pass

    try:
        migrate_cache_db(user_paths.cache_db)
    except Exception as exc:
        LOGGER.warning("cache.db reset: %s", exc)
        try:
            user_paths.cache_db.unlink(missing_ok=True)
            migrate_cache_db(user_paths.cache_db)
        except Exception:
            pass

    if not safe_mode and legacy_data_root is not None:
        _import_legacy(user_paths, Path(legacy_data_root), builtin_paths)

    library_roots: list[Path] = []
    models_data_root: Path | None = None
    if not safe_mode:
        candidates = list(library_root_candidates or [])
        # Prefer existing model locations; never auto-move into LOCALAPPDATA.
        install_models = builtin_paths.install_root / "models"
        if legacy_data_root is not None:
            candidates.append(Path(legacy_data_root) / "models")
            candidates.append(Path(legacy_data_root))
        candidates.extend(
            [
                install_models,
                builtin_paths.install_root / "DoroToolData" / "models",
            ]
        )
        models_data_root = ensure_default_library_root(
            user_paths.user_db, candidates=candidates
        )
        from dorofill.persistence.library_roots import list_library_roots

        library_roots = list_library_roots(user_paths.user_db)

    resolver = ConfigResolver(
        builtin_db=builtin_paths.builtin_db,
        user_db=None if safe_mode else user_paths.user_db,
        characters_asset_root=builtin_paths.characters_source,
        safe_mode=safe_mode
        or not builtin_paths.builtin_db.is_file(),
    )
    try:
        if not builtin_paths.builtin_db.is_file():
            raise BuiltinDatabaseMissingError(
                f"builtin.db not found: {builtin_paths.builtin_db}"
            )
        snapshot = resolver.build_snapshot()
    except Exception as exc:
        LOGGER.exception("resolver snapshot failed: %s", exc)
        if allow_seed:
            try:
                ensure_builtin_db_available(
                    builtin_paths, allow_seed=True, force_seed=True
                )
                resolver = ConfigResolver(
                    builtin_db=builtin_paths.builtin_db,
                    user_db=None,
                    characters_asset_root=builtin_paths.characters_source,
                    safe_mode=True,
                )
                snapshot = resolver.build_snapshot()
                safe_mode = True
                safe_msg = safe_msg or f"resolver failed: {exc}"
            except Exception as seed_exc:
                raise RuntimeError(
                    f"cannot boot persistence: {exc}; seed also failed: {seed_exc}"
                ) from seed_exc
        else:
            # Release: do not write install dir; fail closed with empty-safe message
            safe_mode = True
            safe_msg = safe_msg or str(exc)
            raise RuntimeError(
                f"cannot boot without valid builtin.db in release mode: {exc}"
            ) from exc

    registry = CharacterRegistry()
    registry.load_from_snapshot(snapshot)

    return PersistenceRuntime(
        user_paths=user_paths,
        builtin_paths=builtin_paths,
        resolver=resolver,
        snapshot=snapshot,
        registry=registry,
        safe_mode=safe_mode,
        safe_mode_message=safe_msg,
        library_roots=library_roots,
        models_data_root=models_data_root,
    )


def _import_legacy(
    user_paths: UserDataPaths,
    legacy_root: Path,
    builtin_paths: BuiltinPaths,
) -> None:
    """One-time idempotent import of settings + installed characters."""
    settings_json = legacy_root / "state" / "runtime_settings.json"
    try:
        n = import_runtime_settings_json(user_paths.user_db, settings_json)
        if n:
            LOGGER.info("imported %s legacy settings keys", n)
    except Exception as exc:
        LOGGER.warning("legacy settings import skipped: %s", exc)

    installed = legacy_root / "characters" / "installed"
    if not installed.is_dir():
        return
    from dorofill.persistence.import_characters import import_character_dir_to_user_db

    try:
        count = import_character_dir_to_user_db(
            user_paths.user_db,
            installed,
            skip_keys=_builtin_keys(builtin_paths),
        )
        if count:
            LOGGER.info("imported %s legacy installed characters", count)
    except Exception as exc:
        LOGGER.warning("legacy character import skipped: %s", exc)


def _builtin_keys(builtin_paths: BuiltinPaths) -> set[str]:
    from dorofill.persistence.character_io import list_character_keys
    from dorofill.persistence.connection import DatabaseKind, connection

    try:
        with connection(builtin_paths.builtin_db, kind=DatabaseKind.BUILTIN) as conn:
            return set(list_character_keys(conn))
    except (DatabaseOpenError, OSError):
        return set()


def refresh_registry_snapshot(runtime: PersistenceRuntime) -> CharacterRegistry:
    """Rebuild registry from DB — UI/settings only; never call from Generate."""
    runtime.snapshot = runtime.resolver.build_snapshot()
    runtime.registry.load_from_snapshot(runtime.snapshot)
    return runtime.registry
