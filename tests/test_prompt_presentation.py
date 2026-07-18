"""M2.6.2：中文 Prompt Presentation 纯函数测试。"""

from __future__ import annotations

from pathlib import Path

import pytest

from dorofill.prompt import BuiltPrompt, PromptBuilder
from dorofill.prompt_presentation import (
    NOTICE_MANUAL_EDIT_ZH,
    build_prompt_presentation,
    build_prompt_summary_zh,
    build_prompt_tags_zh,
    fallback_presentation,
    format_prompt_summary_markdown,
    format_prompt_tags_markdown,
)
from dorofill.prompt_types import NormalizedHit
from dorofill.registry import CharacterRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
CHARACTERS_ROOT = REPO_ROOT / "characters"


def _doro():
    registry = CharacterRegistry()
    registry.load(CHARACTERS_ROOT)
    return registry.get("doro")


def _office_built() -> BuiltPrompt:
    return PromptBuilder.build(
        _doro(),
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action="无指定动作",
    )


def test_matched_hits_include_actual_en_tags() -> None:
    built = _office_built()
    phrases = [h.phrase_zh for h in built.matched_hits]
    assert "办公室里" in phrases
    assert "偷偷摸鱼" in phrases
    all_tags = [t for h in built.matched_hits for t in h.en_tags]
    assert "office interior" in all_tags
    assert "office desk" in all_tags
    assert "computer monitor" in all_tags
    assert "secretly slacking off at work" in all_tags
    assert "full body" in built.template_tags
    assert "four legs" in built.template_tags


def test_built_prompt_default_empty_tuples() -> None:
    built = BuiltPrompt(positive="a", negative="b", character_id="x")
    assert built.matched_hits == ()
    assert built.template_tags == ()


def test_office_slacking_tags_and_summary() -> None:
    built = _office_built()
    doro = _doro()
    appearance_labels = tuple(
        (item.match, item.label_zh)
        for item in doro.prompt.appearance_labels_zh
    )
    presentation_labels = tuple(
        (item.match, item.category, item.label_zh)
        for item in doro.prompt.presentation_labels_zh
    )
    tags = build_prompt_tags_zh(
        display_name="Doro",
        final_positive=built.positive,
        matched_hits=built.matched_hits,
        template_tags=built.template_tags,
        emotion_key=built.emotion_key,
        action_key=built.action_key,
        appearance_labels=appearance_labels,
        presentation_labels=presentation_labels,
    )
    assert tags["scene"] == ["办公室", "办公桌", "电脑显示器"]
    assert tags["activity"] == ["偷偷摸鱼"]
    assert tags["expression"] == ["开心"]
    assert tags["composition"] == ["全身"]
    assert "四足" in tags["morphology"]
    assert "非人形" in tags["morphology"]
    assert "Doro" in tags["character"]
    assert "白色小型生物" in tags["character"]
    assert "粉色毛簇" in tags["character"]
    assert "粉色蓬松头发" not in tags["character"]
    assert "fluffy pink hair" not in built.positive
    assert "pink hair tuft" in built.positive

    summary = build_prompt_summary_zh(display_name="Doro", tags_zh=tags)
    for needle in ("办公室", "办公桌", "电脑", "偷偷摸鱼", "开心", "全身", "四足"):
        assert needle in summary, needle
    assert "位于电脑" not in summary
    assert "位于办公桌" not in summary
    assert "位于电脑显示器" not in summary
    assert "位于办公室内" in summary
    assert "在办公桌前" in summary
    assert "面前有电脑显示器" in summary
    assert "正在偷偷摸鱼" in summary
    assert "表情开心" in summary


def test_tag_order_stable_and_deduped() -> None:
    hits = (
        NormalizedHit(
            "办公室里",
            ("office interior", "office desk", "computer monitor"),
        ),
        NormalizedHit(
            "办公室",
            ("office", "office interior", "workplace", "office desk", "computer monitor"),
        ),
    )
    positive = (
        "office interior, office desk, computer monitor, office, workplace"
    )
    tags = build_prompt_tags_zh(
        display_name="Doro",
        final_positive=positive,
        matched_hits=hits,
        template_tags=("full body", "four legs"),
        emotion_key="开心",
    )
    assert tags["scene"] == ["办公室", "办公桌", "电脑显示器", "职场"]
    tags2 = build_prompt_tags_zh(
        display_name="Doro",
        final_positive=positive,
        matched_hits=hits,
        template_tags=("full body", "four legs"),
        emotion_key="开心",
    )
    assert tags == tags2


def test_fidelity_filter_removes_missing_tags() -> None:
    hits = (
        NormalizedHit(
            "办公室里",
            ("office interior", "office desk", "computer monitor"),
        ),
        NormalizedHit("偷偷摸鱼", ("secretly slacking off at work",)),
    )
    # 手动删掉摸鱼相关英文后，动作标签不应再出现
    positive = "office interior, office desk, computer monitor, full body, four legs"
    tags = build_prompt_tags_zh(
        display_name="Doro",
        final_positive=positive,
        matched_hits=hits,
        template_tags=("full body", "four legs"),
        emotion_key="开心",
    )
    assert "偷偷摸鱼" not in tags["activity"]
    assert tags["scene"] == ["办公室", "办公桌", "电脑显示器"]


def test_manual_edit_notice_neutral_wording() -> None:
    built = _office_built()
    presentation = build_prompt_presentation(
        display_name="Doro",
        final_positive=built.positive + ", extra tag",
        final_negative=built.negative,
        snapshot_positive=built.positive,
        snapshot_negative=built.negative,
        matched_hits=built.matched_hits,
        template_tags=built.template_tags,
        emotion_key=built.emotion_key,
        action_key=built.action_key,
    )
    assert presentation.notice_zh == NOTICE_MANUAL_EDIT_ZH
    assert "手动修改" in presentation.summary_zh
    assert "override" not in presentation.summary_zh.casefold()


def test_presentation_does_not_mutate_positive() -> None:
    built = _office_built()
    before = built.positive
    build_prompt_presentation(
        display_name="Doro",
        final_positive=built.positive,
        final_negative=built.negative,
        snapshot_positive=built.positive,
        snapshot_negative=built.negative,
        matched_hits=built.matched_hits,
        template_tags=built.template_tags,
        emotion_key=built.emotion_key,
    )
    assert built.positive == before


def test_pure_function_does_not_swallow_exceptions() -> None:
    class BadHits:
        def __iter__(self):
            raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        build_prompt_tags_zh(
            display_name="Doro",
            final_positive="x",
            matched_hits=BadHits(),  # type: ignore[arg-type]
        )


def test_fallback_presentation() -> None:
    fb = fallback_presentation()
    assert "暂时不可用" in fb.summary_zh
    md = format_prompt_summary_markdown(fb)
    assert "画面预览" in md
    assert format_prompt_tags_markdown(fb.tags_zh)


def test_empty_preview_state() -> None:
    presentation = build_prompt_presentation(has_preview=False)
    assert "预览提示词" in presentation.summary_zh
