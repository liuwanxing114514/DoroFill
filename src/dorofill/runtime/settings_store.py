"""Atomic runtime_settings.json read/merge/write (single writer lock)."""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

from dorofill.runtime.config_migration import strip_comfy_fields_for_save

LOGGER = logging.getLogger(__name__)

_WRITE_LOCK = threading.Lock()

PRELOAD_MODEL_ON_STARTUP_KEY = "preload_model_on_startup"
DEFAULT_PRELOAD_MODEL_ON_STARTUP = True


def load_runtime_settings(path: Path) -> dict[str, Any]:
    """Load settings dict; on parse failure warn and return empty (no silent wipe)."""
    if not path.is_file():
        return {}
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        LOGGER.warning(
            "runtime_settings load failed (%s); keeping empty merge base",
            type(exc).__name__,
        )
        try:
            backup = path.with_suffix(path.suffix + ".bak")
            backup.write_bytes(path.read_bytes())
            LOGGER.warning("runtime_settings backed up to %s", backup.name)
        except OSError:
            pass
        return {}
    if not isinstance(loaded, dict):
        LOGGER.warning("runtime_settings root is not an object; ignoring")
        return {}
    return dict(loaded)


def merge_runtime_settings(
    path: Path,
    updates: dict[str, Any],
    *,
    defaults: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Read → merge updates (preserve unknown keys) → atomic replace.

    Thread-safe via process-wide write lock.
    """
    with _WRITE_LOCK:
        current = load_runtime_settings(path)
        if defaults:
            for key, value in defaults.items():
                current.setdefault(key, value)
        current.update(updates)
        cleaned = strip_comfy_fields_for_save(current)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(cleaned, ensure_ascii=False, indent=2) + "\n"
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(payload, encoding="utf-8")
        os.replace(tmp, path)
        return cleaned


def preload_enabled(settings: dict[str, Any]) -> bool:
    value = settings.get(
        PRELOAD_MODEL_ON_STARTUP_KEY, DEFAULT_PRELOAD_MODEL_ON_STARTUP
    )
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)
