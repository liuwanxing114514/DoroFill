"""Prompt 质量规则：可选动作归一化、标签合并去重（无 LLM）。"""

from __future__ import annotations

# UI / 请求中表示「未指定动作」的占位键（大小写不敏感）
_NONE_ACTION_KEYS = frozenset(
    {
        "",
        "无指定动作",
        "无",
        "none",
        "null",
        "-",
        "—",
    }
)


def normalize_optional_action(action: str | None) -> str | None:
    """把 UI 占位/空值归一为 None，避免默认首项被当成真实选择。"""
    if action is None:
        return None
    stripped = str(action).strip()
    if not stripped:
        return None
    if stripped.casefold() in _NONE_ACTION_KEYS or stripped in _NONE_ACTION_KEYS:
        return None
    return stripped


def merge_prompt_tags(*parts: str) -> str:
    """按出现顺序合并逗号分隔标签，大小写不敏感去重。"""
    seen: set[str] = set()
    ordered: list[str] = []
    for part in parts:
        if not part:
            continue
        for segment in str(part).split(","):
            tag = segment.strip()
            if not tag:
                continue
            key = tag.casefold()
            if key in seen:
                continue
            seen.add(key)
            ordered.append(tag)
    return ", ".join(ordered)


def action_already_in_user_prompt(action_text: str, user_prompt: str) -> bool:
    """自然语言已包含同等动作片段时，避免再拼一份 UI 动作。"""
    action = (action_text or "").strip().casefold()
    user = (user_prompt or "").strip().casefold()
    if not action or not user:
        return False
    if action in user:
        return True
    action_tags = {t.strip() for t in action.split(",") if t.strip()}
    user_tags = {t.strip() for t in user.split(",") if t.strip()}
    return bool(action_tags) and action_tags.issubset(user_tags)


# 构图/形态词：稳定排到 Final Positive 末尾（不改 tag 内容）
_COMPOSITION_TAG_KEYS = frozenset(
    {
        "full body",
        "four legs",
    }
)


def stabilize_positive_tag_order(positive: str) -> str:
    """保持相对顺序去重，仅把构图/形态词移到末尾。"""
    tags = merge_prompt_tags(positive)
    if not tags:
        return ""
    head: list[str] = []
    tail: list[str] = []
    for tag in tags.split(", "):
        if tag.casefold() in _COMPOSITION_TAG_KEYS:
            tail.append(tag)
        else:
            head.append(tag)
    return ", ".join(head + tail)
