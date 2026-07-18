"""LoRA → 角色配置自动匹配（纯函数，无角色 id 硬编码）。"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from dorofill.models import CharacterPackage

GENERIC_MATCH_MESSAGE_ZH = "未识别到专属角色配置，当前使用通用优化。"


class MatchMethod(str, Enum):
    MANUAL = "manual"
    CHARACTER_ID = "character_id"
    TRIGGER = "trigger"
    ALIAS = "alias"
    FILENAME_FULL_WORD = "filename_full_word"
    FILENAME_FUZZY = "filename_fuzzy"
    GENERIC = "generic"


class MatchConfidence(str, Enum):
    HIGH = "high"
    LOW = "low"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class LoraMatchEvidence:
    """一次 LoRA 导入/选择可供匹配的证据。"""

    filename: str = ""
    path: str | None = None
    character_id_hint: str | None = None
    trigger_words: tuple[str, ...] = ()
    manual_character_id: str | None = None


@dataclass(frozen=True, slots=True)
class CharacterMatchResult:
    character_id: str | None
    method: MatchMethod
    confidence: MatchConfidence
    message_zh: str
    apply_character_config: bool
    matched_token: str | None = None


_SPLIT_RE = re.compile(r"[^a-zA-Z0-9]+")


def filename_tokens(filename: str) -> tuple[str, ...]:
    stem = Path(filename or "").name
    if stem.lower().endswith(".safetensors"):
        stem = stem[: -len(".safetensors")]
    parts = [p for p in _SPLIT_RE.split(stem) if p]
    return tuple(parts)


def _casefold_set(values: Sequence[str]) -> set[str]:
    return {str(v).strip().casefold() for v in values if str(v).strip()}


def _full_word_match(filename: str, token: str) -> bool:
    needle = (token or "").strip().casefold()
    if not needle:
        return False
    return needle in {t.casefold() for t in filename_tokens(filename)}


def _fuzzy_substring_match(filename: str, token: str) -> bool:
    """子串命中但非完整词（不得高置信启用专属配置）。"""
    needle = (token or "").strip().casefold()
    if not needle or len(needle) < 3:
        return False
    hay = Path(filename or "").name.casefold()
    if needle not in hay:
        return False
    return not _full_word_match(filename, token)


def _character_triggers(character: CharacterPackage) -> tuple[str, ...]:
    matching = character.matching
    words = list(matching.trigger_words or [])
    trigger = (character.model.trigger_token or "").strip()
    if trigger and trigger not in words:
        words.insert(0, trigger)
    return tuple(words)


def _character_aliases(character: CharacterPackage) -> tuple[str, ...]:
    return tuple(a.strip() for a in (character.matching.aliases or []) if a.strip())


def _character_filename_tokens(character: CharacterPackage) -> tuple[str, ...]:
    configured = [
        t.strip()
        for t in (character.matching.filename_tokens or [])
        if t.strip()
    ]
    if configured:
        return tuple(configured)
    # 未配置时：仅用 character.id 作为完整词候选（仍非硬编码某一角色）
    return (character.id,)


def match_character_for_lora(
    characters: Sequence[CharacterPackage],
    evidence: LoraMatchEvidence,
) -> CharacterMatchResult:
    """按优先级匹配角色配置；模糊文件名不得高置信启用专属配置。"""
    by_id = {c.id: c for c in characters}

    # 1) 用户手动选择
    manual = (evidence.manual_character_id or "").strip()
    if manual:
        if manual in by_id:
            pack = by_id[manual]
            return CharacterMatchResult(
                character_id=pack.id,
                method=MatchMethod.MANUAL,
                confidence=MatchConfidence.HIGH,
                message_zh=(
                    f"已启用专属角色配置：{pack.display_name}（手动选择）。"
                ),
                apply_character_config=True,
                matched_token=manual,
            )
        return CharacterMatchResult(
            character_id=None,
            method=MatchMethod.GENERIC,
            confidence=MatchConfidence.NONE,
            message_zh=GENERIC_MATCH_MESSAGE_ZH,
            apply_character_config=False,
        )

    # 2) character_id 精确匹配
    hint = (evidence.character_id_hint or "").strip()
    if hint and hint in by_id:
        pack = by_id[hint]
        return CharacterMatchResult(
            character_id=pack.id,
            method=MatchMethod.CHARACTER_ID,
            confidence=MatchConfidence.HIGH,
            message_zh=(
                f"已匹配专属角色配置：{pack.display_name}（character_id）。"
            ),
            apply_character_config=True,
            matched_token=hint,
        )

    evidence_triggers = _casefold_set(evidence.trigger_words)

    # 3) trigger word 精确匹配
    for pack in characters:
        for trigger in _character_triggers(pack):
            if trigger.casefold() in evidence_triggers:
                return CharacterMatchResult(
                    character_id=pack.id,
                    method=MatchMethod.TRIGGER,
                    confidence=MatchConfidence.HIGH,
                    message_zh=(
                        f"已匹配专属角色配置：{pack.display_name}（trigger）。"
                    ),
                    apply_character_config=True,
                    matched_token=trigger,
                )

    # 4) alias 精确匹配（对 trigger 列表 / 文件名完整词 / id hint）
    alias_haystack = set(evidence_triggers)
    alias_haystack.update(t.casefold() for t in filename_tokens(evidence.filename))
    if hint:
        alias_haystack.add(hint.casefold())
    for pack in characters:
        for alias in _character_aliases(pack):
            if alias.casefold() in alias_haystack:
                return CharacterMatchResult(
                    character_id=pack.id,
                    method=MatchMethod.ALIAS,
                    confidence=MatchConfidence.HIGH,
                    message_zh=(
                        f"已匹配专属角色配置：{pack.display_name}（alias）。"
                    ),
                    apply_character_config=True,
                    matched_token=alias,
                )

    # 5) 文件名完整词匹配
    for pack in characters:
        for token in _character_filename_tokens(pack):
            if _full_word_match(evidence.filename, token):
                return CharacterMatchResult(
                    character_id=pack.id,
                    method=MatchMethod.FILENAME_FULL_WORD,
                    confidence=MatchConfidence.HIGH,
                    message_zh=(
                        f"已匹配专属角色配置：{pack.display_name}（文件名完整词）。"
                    ),
                    apply_character_config=True,
                    matched_token=token,
                )

    # 模糊文件名：记录但不启用专属配置
    for pack in characters:
        candidates = (
            *_character_filename_tokens(pack),
            *_character_aliases(pack),
            pack.id,
        )
        for token in candidates:
            if _fuzzy_substring_match(evidence.filename, token):
                return CharacterMatchResult(
                    character_id=pack.id,
                    method=MatchMethod.FILENAME_FUZZY,
                    confidence=MatchConfidence.LOW,
                    message_zh=(
                        f"文件名仅模糊命中「{pack.display_name}」，"
                        f"未高置信启用专属配置。{GENERIC_MATCH_MESSAGE_ZH}"
                    ),
                    apply_character_config=False,
                    matched_token=token,
                )

    # 6) 通用兜底
    return CharacterMatchResult(
        character_id=None,
        method=MatchMethod.GENERIC,
        confidence=MatchConfidence.NONE,
        message_zh=GENERIC_MATCH_MESSAGE_ZH,
        apply_character_config=False,
    )


def format_match_status_markdown(result: CharacterMatchResult) -> str:
    return f"**角色配置：** {result.message_zh}"


def resolve_prompt_character(
    result: CharacterMatchResult,
    characters: Sequence[CharacterPackage],
) -> CharacterPackage:
    """匹配成功返回专属角色包；否则返回通用兜底（无专属外观/形态/negative）。"""
    from dorofill.generic_character import build_generic_character_package

    if result.apply_character_config and result.character_id:
        for pack in characters:
            if pack.id == result.character_id:
                return pack
    return build_generic_character_package()


def build_match_evidence_for_lora_file(
    path: Path | str | None,
    *,
    manual_character_id: str | None = None,
    character_id_hint: str | None = None,
) -> LoraMatchEvidence:
    """从 LoRA 文件构造匹配证据（读取 metadata trigger 候选）。"""
    from dorofill.lora_metadata import load_lora_trigger_candidates

    file_path = Path(path) if path else None
    filename = file_path.name if file_path is not None else ""
    triggers = load_lora_trigger_candidates(file_path) if file_path else ()
    return LoraMatchEvidence(
        filename=filename,
        path=str(file_path) if file_path is not None else None,
        character_id_hint=character_id_hint,
        trigger_words=triggers,
        manual_character_id=manual_character_id,
    )
