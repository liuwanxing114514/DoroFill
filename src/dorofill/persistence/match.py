"""LoRA match rules loaded from DB; algorithm stays in code (no character id hardcoding)."""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from dorofill.character_match import (
    GENERIC_MATCH_MESSAGE_ZH,
    CharacterMatchResult,
    MatchConfidence,
    MatchMethod,
    filename_tokens,
)
from dorofill.generic_character import build_generic_character_package
from dorofill.models import CharacterPackage

_SPLIT_RE = re.compile(r"[^a-zA-Z0-9]+")


class RuleSourceRank(int, Enum):
    USER = 0
    IMPORTED = 1
    BUILTIN = 2


class MatchTypeRank(int, Enum):
    FILE_HASH = 0
    METADATA_ID = 1
    FULL_NAME = 2
    ALIAS = 3
    KEYWORD = 4
    FUZZY = 5
    MANUAL_BIND = -1  # handled before tiers when present with evidence


@dataclass(frozen=True, slots=True)
class MatchRule:
    rule_id: str
    profile_key: str | None
    character_key: str | None
    match_type: str
    pattern: str
    priority: int
    source: str
    is_enabled: bool


@dataclass(frozen=True, slots=True)
class LoraMatchEvidenceV2:
    filename: str = ""
    path: str | None = None
    sha256: str | None = None
    metadata_id: str | None = None
    display_name: str | None = None
    trigger_words: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    manual_character_id: str | None = None
    character_id_hint: str | None = None


def _source_rank(source: str) -> int:
    s = (source or "").strip().lower()
    if s == "user":
        return RuleSourceRank.USER
    if s == "imported":
        return RuleSourceRank.IMPORTED
    return RuleSourceRank.BUILTIN


def _type_rank(match_type: str) -> int | None:
    mapping = {
        "manual_bind": MatchTypeRank.MANUAL_BIND,
        "file_hash": MatchTypeRank.FILE_HASH,
        "metadata_id": MatchTypeRank.METADATA_ID,
        "full_name": MatchTypeRank.FULL_NAME,
        "alias": MatchTypeRank.ALIAS,
        "keyword": MatchTypeRank.KEYWORD,
        "fuzzy": MatchTypeRank.FUZZY,
    }
    return mapping.get(match_type)


def load_match_rules(conn: sqlite3.Connection) -> list[MatchRule]:
    rows = conn.execute(
        """
        SELECT rule_id, profile_key, character_key, match_type, pattern,
               priority, source, is_enabled
        FROM lora_match_rules
        WHERE is_enabled = 1
        """
    ).fetchall()
    return [
        MatchRule(
            rule_id=str(r["rule_id"]),
            profile_key=r["profile_key"],
            character_key=r["character_key"],
            match_type=str(r["match_type"]),
            pattern=str(r["pattern"]),
            priority=int(r["priority"]),
            source=str(r["source"]),
            is_enabled=bool(r["is_enabled"]),
        )
        for r in rows
    ]


def merge_rule_lists(*lists: Sequence[MatchRule]) -> list[MatchRule]:
    by_id: dict[str, MatchRule] = {}
    for rules in lists:
        for rule in rules:
            if not rule.is_enabled:
                continue
            # Prefer user over imported over builtin when same rule_id
            existing = by_id.get(rule.rule_id)
            if existing is None or _source_rank(rule.source) < _source_rank(
                existing.source
            ):
                by_id[rule.rule_id] = rule
    return list(by_id.values())


def _casefold_set(values: Sequence[str]) -> set[str]:
    return {str(v).strip().casefold() for v in values if str(v).strip()}


def _full_word_match(filename: str, token: str) -> bool:
    needle = (token or "").strip().casefold()
    if not needle:
        return False
    return needle in {t.casefold() for t in filename_tokens(filename)}


def _fuzzy_substring_match(filename: str, token: str) -> bool:
    needle = (token or "").strip().casefold()
    if not needle or len(needle) < 3:
        return False
    hay = Path(filename or "").name.casefold()
    if needle not in hay:
        return False
    return not _full_word_match(filename, token)


def _rule_matches(rule: MatchRule, evidence: LoraMatchEvidenceV2) -> bool:
    pat = (rule.pattern or "").strip()
    if not pat:
        return False
    mt = rule.match_type
    if mt == "file_hash":
        return bool(evidence.sha256) and evidence.sha256.strip().lower() == pat.lower()
    if mt == "metadata_id":
        return bool(evidence.metadata_id) and evidence.metadata_id.casefold() == pat.casefold()
    if mt == "full_name":
        name = Path(evidence.filename or "").name.casefold()
        disp = (evidence.display_name or "").casefold()
        return name == Path(pat).name.casefold() or disp == pat.casefold()
    if mt == "alias":
        hay = _casefold_set(evidence.trigger_words) | _casefold_set(evidence.aliases)
        hay.update(t.casefold() for t in filename_tokens(evidence.filename))
        if evidence.character_id_hint:
            hay.add(evidence.character_id_hint.casefold())
        return pat.casefold() in hay
    if mt == "keyword":
        # multi-keyword: all space-separated tokens must appear as full words
        parts = [p for p in _SPLIT_RE.split(pat) if p]
        if len(parts) <= 1:
            return _full_word_match(evidence.filename, pat)
        toks = {t.casefold() for t in filename_tokens(evidence.filename)}
        return all(p.casefold() in toks for p in parts)
    if mt == "fuzzy":
        return _fuzzy_substring_match(evidence.filename, pat)
    if mt == "manual_bind":
        return False  # applied via evidence.manual_character_id
    return False


def match_with_rules(
    characters: Sequence[CharacterPackage],
    evidence: LoraMatchEvidenceV2,
    rules: Sequence[MatchRule],
) -> CharacterMatchResult:
    by_id = {c.id: c for c in characters}

    manual = (evidence.manual_character_id or "").strip()
    if manual:
        if manual in by_id:
            pack = by_id[manual]
            return CharacterMatchResult(
                character_id=pack.id,
                method=MatchMethod.MANUAL,
                confidence=MatchConfidence.HIGH,
                message_zh=f"已启用专属角色配置：{pack.display_name}（手动选择）。",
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

    hint = (evidence.character_id_hint or "").strip()
    if hint and hint in by_id:
        pack = by_id[hint]
        return CharacterMatchResult(
            character_id=pack.id,
            method=MatchMethod.CHARACTER_ID,
            confidence=MatchConfidence.HIGH,
            message_zh=f"已匹配专属角色配置：{pack.display_name}（character_id）。",
            apply_character_config=True,
            matched_token=hint,
        )

    enabled = [r for r in rules if r.is_enabled and r.character_key]
    # Sort: match tier, then source rank, then priority asc, then rule_id
    def sort_key(r: MatchRule) -> tuple:
        tr = _type_rank(r.match_type)
        if tr is None:
            tr = 99
        return (int(tr), _source_rank(r.source), r.priority, r.rule_id)

    candidates: list[tuple[MatchRule, CharacterPackage]] = []
    for rule in sorted(enabled, key=sort_key):
        if not _rule_matches(rule, evidence):
            continue
        pack = by_id.get(rule.character_key or "")
        if pack is None:
            continue
        candidates.append((rule, pack))

    if not candidates:
        return CharacterMatchResult(
            character_id=None,
            method=MatchMethod.GENERIC,
            confidence=MatchConfidence.NONE,
            message_zh=GENERIC_MATCH_MESSAGE_ZH,
            apply_character_config=False,
        )

    # Group by tier+source; if multiple characters conflict at best tier → no bind
    best = candidates[0]
    best_tier = _type_rank(best[0].match_type)
    best_source = _source_rank(best[0].source)
    same = [
        c
        for c in candidates
        if _type_rank(c[0].match_type) == best_tier
        and _source_rank(c[0].source) == best_source
    ]
    char_ids = {c[1].id for c in same}
    if len(char_ids) > 1:
        return CharacterMatchResult(
            character_id=None,
            method=MatchMethod.GENERIC,
            confidence=MatchConfidence.LOW,
            message_zh=(
                "多条规则冲突，无法稳定绑定。" + GENERIC_MATCH_MESSAGE_ZH
            ),
            apply_character_config=False,
        )

    rule, pack = best
    is_fuzzy = rule.match_type == "fuzzy"
    method_map = {
        "file_hash": MatchMethod.TRIGGER,
        "metadata_id": MatchMethod.TRIGGER,
        "full_name": MatchMethod.FILENAME_FULL_WORD,
        "alias": MatchMethod.ALIAS,
        "keyword": MatchMethod.FILENAME_FULL_WORD,
        "fuzzy": MatchMethod.FILENAME_FUZZY,
    }
    method = method_map.get(rule.match_type, MatchMethod.GENERIC)
    if is_fuzzy:
        return CharacterMatchResult(
            character_id=pack.id,
            method=method,
            confidence=MatchConfidence.LOW,
            message_zh=(
                f"文件名仅模糊命中「{pack.display_name}」，"
                f"未高置信启用专属配置。{GENERIC_MATCH_MESSAGE_ZH}"
            ),
            apply_character_config=False,
            matched_token=rule.pattern,
        )

    return CharacterMatchResult(
        character_id=pack.id,
        method=method,
        confidence=MatchConfidence.HIGH,
        message_zh=(
            f"已匹配专属角色配置：{pack.display_name}（{rule.match_type}/{rule.source}）。"
        ),
        apply_character_config=True,
        matched_token=rule.pattern,
    )


def resolve_prompt_character(
    result: CharacterMatchResult,
    characters: Sequence[CharacterPackage],
) -> CharacterPackage:
    if result.apply_character_config and result.character_id:
        for pack in characters:
            if pack.id == result.character_id:
                return pack
    return build_generic_character_package()
