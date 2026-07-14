"""纯函数 Prompt 拼接：角色配置 + 用户字段 → 内部 prompt。

不访问网络、不调用 ComfyUI；仅做字符串组装与中文标准化，供推理管线消费。
"""

from __future__ import annotations

from dataclasses import dataclass

from dorofill.models import CharacterPackage
from dorofill.normalize import NormalizedInput, normalize_user_input


@dataclass(frozen=True, slots=True)
class BuiltPrompt:
    """一次拼装结果。

    ``positive`` / ``negative`` 是发给模型的主负向词；
    其余字段便于调试与 UI 回显预设解析结果。
    """

    positive: str
    negative: str
    character_id: str
    emotion_key: str | None = None
    action_key: str | None = None
    emotion_text: str = ""
    action_text: str = ""
    user_prompt: str = ""
    user_input_raw: str = ""
    explanation: str = ""


class PromptBuilder:
    """按角色包模板拼装内部 Prompt。

    预设键（如中文「开心」）优先查 ``presets``；查不到则把输入当作原文片段，
    避免 UI 层硬编码某个角色的标签表。自由输入经 ``normalize_user_input`` 英文化。
    """

    @staticmethod
    def resolve_preset(
        presets: dict[str, str], key: str | None
    ) -> tuple[str | None, str]:
        """返回 ``(保留的键或 None, 英文/原文片段)``。"""
        if key is None:
            return None, ""
        stripped = key.strip()
        if not stripped:
            return None, ""
        mapped = presets.get(stripped)
        if mapped is not None:
            return stripped, mapped
        # 非预设键：若为中文短语，尝试全局标准化；否则原文
        normalized = normalize_user_input(stripped)
        if normalized.changed and normalized.english:
            return stripped, normalized.english
        return stripped, stripped

    @classmethod
    def build(
        cls,
        character: CharacterPackage,
        user_input: str = "",
        emotion: str | None = None,
        action: str | None = None,
    ) -> BuiltPrompt:
        emotion_key, emotion_text = cls.resolve_preset(
            character.presets.emotions, emotion
        )
        action_key, action_text = cls.resolve_preset(
            character.presets.actions, action
        )
        normalized = normalize_user_input(user_input)
        user_prompt = normalized.english

        filled = character.prompt.template.format(
            trigger=character.model.trigger_token,
            base_prompt=character.prompt.base_prompt,
            user_prompt=user_prompt,
            emotion=emotion_text,
            action=action_text,
        )

        explanation_parts = [
            f"角色: {character.display_name} ({character.id})",
        ]
        if emotion_key:
            explanation_parts.append(f"情绪: {emotion_key} → {emotion_text}")
        if action_key:
            explanation_parts.append(f"动作: {action_key} → {action_text}")
        if normalized.explanation:
            explanation_parts.append(normalized.explanation)
        elif user_prompt:
            explanation_parts.append(f"自由输入: {user_prompt}")

        return BuiltPrompt(
            positive=_collapse_comma_segments(filled),
            negative=character.prompt.negative_prompt,
            character_id=character.id,
            emotion_key=emotion_key,
            action_key=action_key,
            emotion_text=emotion_text,
            action_text=action_text,
            user_prompt=user_prompt,
            user_input_raw=normalized.raw,
            explanation=" | ".join(explanation_parts),
        )


def _collapse_comma_segments(text: str) -> str:
    """去掉因空占位产生的空段，得到 ``a, b, c`` 形式。"""
    parts = (segment.strip() for segment in text.split(","))
    return ", ".join(part for part in parts if part)


# 结果类型；normalize_user_input 请从 dorofill.normalize 导入
__all__ = ["BuiltPrompt", "PromptBuilder", "NormalizedInput"]
