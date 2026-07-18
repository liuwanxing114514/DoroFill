"""Local inference engine kind (orthogonal to RuntimeMode).

M2.6+: only Diffusers. Deprecated ``comfy`` values migrate to DIFFUSERS.
"""

from __future__ import annotations

import logging
from enum import Enum

LOGGER = logging.getLogger(__name__)

_DEPRECATED_COMFY_VALUES = frozenset({"comfy", "comfyui", "local_comfyui"})


class LocalEngine(str, Enum):
    """Router ``local`` slot implementation. Single value since M2.6."""

    DIFFUSERS = "diffusers"

    @classmethod
    def parse(cls, value: LocalEngine | str) -> LocalEngine:
        if isinstance(value, cls):
            return value
        key = str(value).strip().lower()
        if key in _DEPRECATED_COMFY_VALUES:
            LOGGER.warning(
                "config migration (M2.6): local_engine=%r → %s; "
                "ComfyUI is no longer a product backend",
                value,
                cls.DIFFUSERS.value,
            )
            return cls.DIFFUSERS
        try:
            return cls(key)
        except ValueError as exc:
            raise ValueError(
                f"unknown local engine: {value!r}; "
                f"expected {[e.value for e in cls]} "
                f"(deprecated comfy values migrate to diffusers)"
            ) from exc
