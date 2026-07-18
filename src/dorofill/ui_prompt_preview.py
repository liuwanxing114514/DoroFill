"""UI 层：生成前 Prompt Preview / Snapshot 状态机（纯函数）。

预览与失效判断仅在 UI 层；生成路径通过 ``prompt_override`` 注入快照文本，
不重新隐式调用 PromptBuilder。本地 Diffusers 与云端共用本模块。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from enum import Enum

from dorofill.models import CharacterPackage
from dorofill.prompt import BuiltPrompt
from dorofill.prompt_types import NormalizedHit


class PromptPreviewState(str, Enum):
    NONE = "none"
    PREVIEWED = "previewed"
    STALE = "stale"


STATUS_LABEL_NONE = "未预览"
STATUS_LABEL_PREVIEWED = "已预览，待生成"
STATUS_LABEL_STALE = "参数已变更，请重新预览"

_STATUS_LABELS: dict[PromptPreviewState, str] = {
    PromptPreviewState.NONE: STATUS_LABEL_NONE,
    PromptPreviewState.PREVIEWED: STATUS_LABEL_PREVIEWED,
    PromptPreviewState.STALE: STATUS_LABEL_STALE,
}

ERROR_NO_PREVIEW = "请先预览提示词后再开始生成。"
ERROR_STALE_PREVIEW = "参数已变更，请重新预览提示词后再开始生成。"
ERROR_FINGERPRINT_MISMATCH = "预览已失效（表单与快照不一致），请重新预览后再生成。"


@dataclass(frozen=True, slots=True)
class PromptPreviewSnapshot:
    fingerprint: str
    positive: str
    negative: str
    trigger: str
    lora_weight: float
    seed: int
    width: int
    height: int
    steps: int
    guidance_scale: float
    character_id: str
    emotion_key: str | None = None
    action_key: str | None = None
    emotion_text: str = ""
    action_text: str = ""
    user_prompt: str = ""
    user_input_raw: str = ""
    explanation: str = ""
    matched_hits: tuple[NormalizedHit, ...] = ()
    template_tags: tuple[str, ...] = ()
    # Resolved character DTO frozen at Preview time (Generate must not re-resolve DB).
    character: CharacterPackage | None = None
    # Absolute LoRA path frozen at Preview (Generate must not re-query library/DB).
    lora_resolved_path: str | None = None
    lora_resolve_source: str = ""


def prompt_preview_status_label(state: PromptPreviewState | str | None) -> str:
    resolved = _coerce_state(state)
    return _STATUS_LABELS[resolved]


def build_preview_fingerprint(
    *,
    character_id: str,
    user_input: str,
    emotion: str | None,
    action: str | None,
    lora_weight: float,
    seed: int,
    aspect_ratio: str,
    width: int | None,
    height: int | None,
    steps: int,
    guidance_scale: float,
) -> str:
    """对会影响 PromptBuilder 或最终请求的字段做稳定指纹。"""
    payload = {
        "character_id": str(character_id or ""),
        "user_input": str(user_input or ""),
        "emotion": (emotion or None),
        "action": (action or None),
        "lora_weight": float(lora_weight),
        "seed": int(seed),
        "aspect_ratio": str(aspect_ratio or ""),
        "width": int(width) if width is not None else None,
        "height": int(height) if height is not None else None,
        "steps": int(steps),
        "guidance_scale": float(guidance_scale),
    }
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def create_prompt_preview_snapshot(
    *,
    built: BuiltPrompt,
    fingerprint: str,
    trigger: str,
    lora_weight: float,
    seed: int,
    width: int,
    height: int,
    steps: int,
    guidance_scale: float,
    character: CharacterPackage | None = None,
    lora_resolved_path: str | None = None,
    lora_resolve_source: str = "",
) -> PromptPreviewSnapshot:
    return PromptPreviewSnapshot(
        fingerprint=fingerprint,
        positive=built.positive,
        negative=built.negative,
        trigger=str(trigger or ""),
        lora_weight=float(lora_weight),
        seed=int(seed),
        width=int(width),
        height=int(height),
        steps=int(steps),
        guidance_scale=float(guidance_scale),
        character_id=built.character_id,
        emotion_key=built.emotion_key,
        action_key=built.action_key,
        emotion_text=built.emotion_text,
        action_text=built.action_text,
        user_prompt=built.user_prompt,
        user_input_raw=built.user_input_raw,
        explanation=built.explanation,
        matched_hits=built.matched_hits,
        template_tags=built.template_tags,
        character=character,
        lora_resolved_path=lora_resolved_path,
        lora_resolve_source=lora_resolve_source or "",
    )


def mark_preview_stale_if_needed(
    state: PromptPreviewState | str | None,
    snapshot: PromptPreviewSnapshot | None,
    current_fingerprint: str,
) -> PromptPreviewState:
    """表单指纹与快照不一致时标记 STALE；NONE 保持不变。"""
    resolved = _coerce_state(state)
    if resolved is PromptPreviewState.NONE:
        return PromptPreviewState.NONE
    if snapshot is None:
        return PromptPreviewState.STALE
    if snapshot.fingerprint != current_fingerprint:
        return PromptPreviewState.STALE
    return PromptPreviewState.PREVIEWED


def can_generate_from_preview(
    state: PromptPreviewState | str | None,
    snapshot: PromptPreviewSnapshot | None,
    current_fingerprint: str,
) -> tuple[bool, str]:
    """生成前校验：必须 PREVIEWED，且指纹与快照一致。"""
    resolved = _coerce_state(state)
    if snapshot is None or resolved is PromptPreviewState.NONE:
        return False, ERROR_NO_PREVIEW
    if resolved is PromptPreviewState.STALE:
        return False, ERROR_STALE_PREVIEW
    if snapshot.fingerprint != current_fingerprint:
        return False, ERROR_FINGERPRINT_MISMATCH
    if resolved is not PromptPreviewState.PREVIEWED:
        return False, ERROR_NO_PREVIEW
    return True, ""


def build_prompt_override_from_final_text(
    *,
    positive: str,
    negative: str,
    snapshot: PromptPreviewSnapshot,
) -> BuiltPrompt:
    """用当前 Final 文本框内容构造 BuiltPrompt；元数据取自快照。"""
    return BuiltPrompt(
        positive=str(positive or ""),
        negative=str(negative or ""),
        character_id=snapshot.character_id,
        emotion_key=snapshot.emotion_key,
        action_key=snapshot.action_key,
        emotion_text=snapshot.emotion_text,
        action_text=snapshot.action_text,
        user_prompt=snapshot.user_prompt,
        user_input_raw=snapshot.user_input_raw,
        explanation=snapshot.explanation,
        matched_hits=snapshot.matched_hits,
        template_tags=snapshot.template_tags,
    )


def format_preview_metadata_line(snapshot: PromptPreviewSnapshot | None) -> str:
    if snapshot is None:
        return ""
    return (
        f"trigger={snapshot.trigger} | "
        f"LoRA={snapshot.lora_weight:g} | "
        f"seed={snapshot.seed} | "
        f"{snapshot.width}×{snapshot.height} | "
        f"steps={snapshot.steps} | "
        f"CFG={snapshot.guidance_scale:g}"
    )


def _coerce_state(state: PromptPreviewState | str | None) -> PromptPreviewState:
    if isinstance(state, PromptPreviewState):
        return state
    if state is None or state == "":
        return PromptPreviewState.NONE
    try:
        return PromptPreviewState(str(state))
    except ValueError:
        return PromptPreviewState.NONE


__all__ = [
    "ERROR_FINGERPRINT_MISMATCH",
    "ERROR_NO_PREVIEW",
    "ERROR_STALE_PREVIEW",
    "PromptPreviewSnapshot",
    "PromptPreviewState",
    "STATUS_LABEL_NONE",
    "STATUS_LABEL_PREVIEWED",
    "STATUS_LABEL_STALE",
    "build_preview_fingerprint",
    "build_prompt_override_from_final_text",
    "can_generate_from_preview",
    "create_prompt_preview_snapshot",
    "format_preview_metadata_line",
    "mark_preview_stale_if_needed",
    "prompt_preview_status_label",
]
