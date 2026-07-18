"""Ignore / migrate deprecated ComfyUI settings (M2.6)."""

from __future__ import annotations

import logging
from typing import Any

from dorofill.runtime.local_engine import LocalEngine

LOGGER = logging.getLogger(__name__)

# Keys that must never be written back after M2.6.
DEPRECATED_COMFY_KEYS = frozenset(
    {
        "comfy_url",
        "workflow_path",
        "comfy_models_dir",
        "comfy_loras_dir",
        "comfy_checkpoints_dir",
        "comfyui_url",
        "comfy",
    }
)


def migrate_runtime_settings(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Return a cleaned settings dict safe for Diffusers-only runtime.

    - Drops deprecated Comfy fields (logged).
    - Maps ``local_engine=comfy`` → ``diffusers``.
    - Never raises on unknown / legacy keys.
    """
    if not raw:
        return {}
    out = dict(raw)
    dropped: list[str] = []
    for key in list(out):
        if key in DEPRECATED_COMFY_KEYS:
            dropped.append(key)
            del out[key]
    if dropped:
        LOGGER.warning(
            "config migration (M2.6): ignoring deprecated Comfy fields: %s",
            ", ".join(sorted(dropped)),
        )

    if "local_engine" in out:
        try:
            out["local_engine"] = LocalEngine.parse(out["local_engine"]).value
        except ValueError:
            LOGGER.warning(
                "config migration (M2.6): invalid local_engine=%r → diffusers",
                out.get("local_engine"),
            )
            out["local_engine"] = LocalEngine.DIFFUSERS.value
    return out


def strip_comfy_fields_for_save(raw: dict[str, Any] | None) -> dict[str, Any]:
    """Ensure newly persisted settings never contain Comfy keys."""
    cleaned = migrate_runtime_settings(raw)
    for key in list(cleaned):
        if key in DEPRECATED_COMFY_KEYS or key.startswith("comfy"):
            cleaned.pop(key, None)
    return cleaned
