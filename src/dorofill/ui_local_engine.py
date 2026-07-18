"""UI 层：Diffusers LoRA 权重校验（纯函数）。

M2.6 起本地引擎固定为 Diffusers；不再提供引擎切换 Radio。
"""

from __future__ import annotations

from dorofill.inference.diffusers_lora import LORA_WEIGHT_MAX, LORA_WEIGHT_MIN
from dorofill.runtime.local_engine import LocalEngine


def validate_ui_lora_weight_for_engine(
    engine: LocalEngine | str, weight: float
) -> float:
    """Diffusers: 仅允许 0.0–1.0；不 clamp。"""
    _ = LocalEngine.parse(engine)  # migrate deprecated comfy → diffusers
    value = float(weight)
    if value < LORA_WEIGHT_MIN or value > LORA_WEIGHT_MAX:
        raise ValueError(
            f"LoRA 权重须在 {LORA_WEIGHT_MIN}–{LORA_WEIGHT_MAX} 之间（Diffusers），"
            f"当前为 {value}"
        )
    return value
