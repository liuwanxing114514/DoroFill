"""checkpoint_id → common on-disk filename candidates (no paths)."""

from __future__ import annotations

# Logical catalog / character checkpoint_id → basename candidates.
DEFAULT_CHECKPOINT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "animagine-xl-4": (
        "animagine-xl-4.0.safetensors",
        "animagineXL40_v4Opt.safetensors",
        "AnimagineXL40_v4.safetensors",
        "animagine-xl-4.0",
    ),
}
