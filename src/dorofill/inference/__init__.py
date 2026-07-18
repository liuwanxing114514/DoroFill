"""Local inference helpers (Diffusers session; not wired to UI/Router yet)."""

from dorofill.inference.diffusers_lora import (
    DEFAULT_ADAPTER_NAME,
    DEFAULT_LORA_WEIGHT,
    LORA_WEIGHT_MAX,
    LORA_WEIGHT_MIN,
    DiffusersGenerateRequest,
    DiffusersLoraSession,
    DiffusersPaths,
    resolve_lora_weight,
)

__all__ = [
    "DEFAULT_ADAPTER_NAME",
    "DEFAULT_LORA_WEIGHT",
    "LORA_WEIGHT_MAX",
    "LORA_WEIGHT_MIN",
    "DiffusersGenerateRequest",
    "DiffusersLoraSession",
    "DiffusersPaths",
    "resolve_lora_weight",
]
