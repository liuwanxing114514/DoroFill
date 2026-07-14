"""中文自由输入标准化与 PromptBuilder 映射。"""

from __future__ import annotations

from pathlib import Path

from dorofill.normalize import contains_cjk, normalize_user_input
from dorofill.prompt import PromptBuilder
from dorofill.registry import CharacterRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
CHARACTERS_ROOT = REPO_ROOT / "characters"


def test_normalize_english_passthrough() -> None:
    result = normalize_user_input("holding a coffee cup")
    assert result.english == "holding a coffee cup"
    assert contains_cjk(result.raw) is False


def test_normalize_chinese_phrase() -> None:
    result = normalize_user_input("加班赶方案")
    assert "working overtime" in result.english
    assert "proposal" in result.english
    assert result.changed is True


def test_normalize_mixed_and_unknown_cjk_stripped() -> None:
    result = normalize_user_input("加班 XYZ")
    assert "working overtime" in result.english
    assert "XYZ" in result.english


def test_prompt_builder_normalizes_free_input() -> None:
    registry = CharacterRegistry()
    registry.load(CHARACTERS_ROOT)
    doro = registry.get("doro")
    built = PromptBuilder.build(
        doro,
        user_input="加班赶方案",
        emotion="无语",
        action="上班",
    )
    assert "working overtime" in built.positive
    assert "speechless" in built.positive
    assert "working in an office" in built.positive
    assert "加班" in built.explanation or "标准化" in built.explanation


def test_both_characters_share_builder() -> None:
    registry = CharacterRegistry()
    registry.load(CHARACTERS_ROOT)
    for cid in ("doro", "demo_pup"):
        built = PromptBuilder.build(
            registry.get(cid),
            user_input="摸鱼",
            emotion=None,
            action=None,
        )
        assert built.character_id == cid
        assert "slacking off" in built.positive
