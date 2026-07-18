"""M2.6.1 Prompt Quality Fix：默认动作、办公室场景、四足 negative。"""

from __future__ import annotations

from pathlib import Path

from dorofill.normalize import normalize_user_input
from dorofill.prompt import PromptBuilder
from dorofill.prompt_rules import merge_prompt_tags, normalize_optional_action
from dorofill.registry import CharacterRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
CHARACTERS_ROOT = REPO_ROOT / "characters"
FIXTURE_PUP = REPO_ROOT / "tests" / "fixtures" / "characters" / "demo_pup"


def _doro() -> CharacterRegistry:
    reg = CharacterRegistry()
    reg.load(CHARACTERS_ROOT)
    return reg


def test_normalize_optional_action_treats_placeholders_as_none() -> None:
    assert normalize_optional_action(None) is None
    assert normalize_optional_action("") is None
    assert normalize_optional_action("无指定动作") is None
    assert normalize_optional_action("None") is None
    assert normalize_optional_action("打滚") == "打滚"


def test_no_rolling_when_action_unspecified() -> None:
    doro = _doro().get("doro")
    built = PromptBuilder.build(
        doro,
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action="无指定动作",
    )
    assert "rolling on the ground" not in built.positive
    assert built.action_key is None


def test_rolling_when_action_explicitly_selected() -> None:
    doro = _doro().get("doro")
    built = PromptBuilder.build(
        doro,
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action="打滚",
    )
    assert "rolling on the ground" in built.positive
    assert built.action_key == "打滚"


def test_office_secretly_slacking_keeps_scene_elements() -> None:
    doro = _doro().get("doro")
    built = PromptBuilder.build(
        doro,
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action=None,
    )
    pos = built.positive
    assert "office interior" in pos
    assert "office desk" in pos
    assert "computer monitor" in pos
    assert "secretly slacking off at work" in pos
    assert "rolling on the ground" not in pos


def test_office_working_at_computer_not_slacking() -> None:
    doro = _doro().get("doro")
    built = PromptBuilder.build(
        doro,
        user_input="办公室里使用电脑工作",
        emotion=None,
        action=None,
    )
    pos = built.positive
    assert "office interior" in pos
    assert "office desk" in pos
    assert "computer" in pos
    assert "working at a computer" in pos
    assert "slacking off" not in pos
    assert "rolling on the ground" not in pos


def test_grass_happy_rolling_from_natural_language() -> None:
    doro = _doro().get("doro")
    built = PromptBuilder.build(
        doro,
        user_input="在草地上开心地打滚",
        emotion="开心",
        action=None,
    )
    pos = built.positive
    assert "grass field" in pos
    assert "rolling on the ground" in pos
    assert "happy expression" in pos


def test_doro_negative_blocks_human_hands() -> None:
    doro = _doro().get("doro")
    built = PromptBuilder.build(doro, user_input="摸鱼", action=None)
    neg = built.negative
    for tag in (
        "human hands",
        "fingers",
        "human arms",
        "humanoid",
        "bipedal",
        "extra limbs",
        "messy hair",
        "misshapen head",
    ):
        assert tag in neg


def test_non_quadruped_fixture_does_not_ban_hands(tmp_path: Path) -> None:
    root = tmp_path / "chars"
    (root / "demo_pup").mkdir(parents=True)
    (root / "demo_pup" / "character.json").write_text(
        (FIXTURE_PUP / "character.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    reg = CharacterRegistry()
    reg.load(root)
    pup = reg.get("demo_pup")
    built = PromptBuilder.build(pup, user_input="摸鱼", action=None)
    assert "human hands" not in built.negative
    assert "humanoid" not in built.negative
    assert "fingers" not in built.negative


def test_merge_prompt_tags_dedupes_stable_order() -> None:
    assert (
        merge_prompt_tags(
            "office interior, office desk",
            "office desk, secretly slacking off at work",
            "office interior",
        )
        == "office interior, office desk, secretly slacking off at work"
    )


def test_nl_rolling_does_not_duplicate_ui_rolling() -> None:
    doro = _doro().get("doro")
    built = PromptBuilder.build(
        doro,
        user_input="在草地上打滚",
        emotion=None,
        action="打滚",
    )
    assert built.positive.count("rolling on the ground") == 1


def test_prompt_order_scene_before_action_before_emotion() -> None:
    doro = _doro().get("doro")
    built = PromptBuilder.build(
        doro,
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action="打滚",
    )
    pos = built.positive
    i_office = pos.index("office interior")
    i_roll = pos.index("rolling on the ground")
    i_happy = pos.index("happy expression")
    assert i_office < i_roll < i_happy


def test_composition_tags_after_scene_action_emotion() -> None:
    doro = _doro().get("doro")
    built = PromptBuilder.build(
        doro,
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action=None,
    )
    pos = built.positive
    i_appearance = pos.index("pink hair tuft")
    i_office = pos.index("office interior")
    i_slack = pos.index("secretly slacking off at work")
    i_happy = pos.index("happy expression")
    i_full = pos.index("full body")
    i_legs = pos.index("four legs")
    assert i_appearance < i_office < i_slack < i_happy < i_full < i_legs
    assert pos.endswith("full body, four legs")


def test_case_a_final_positive_stable_order() -> None:
    doro = _doro().get("doro")
    built = PromptBuilder.build(
        doro,
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action="无指定动作",
    )
    assert built.positive == (
        "drx_doro, "
        "a small white quadrupedal chibi creature with a pink hair tuft, "
        "office interior, office desk, computer monitor, "
        "secretly slacking off at work, "
        "happy expression, cheerful, "
        "full body, four legs"
    )


def test_normalize_office_phrases_directly() -> None:
    result = normalize_user_input("办公室里偷偷摸鱼")
    assert "office interior" in result.english
    assert "office desk" in result.english
    assert "computer monitor" in result.english
    assert "secretly slacking off at work" in result.english


def test_normalize_office_not_only_at_sentence_start() -> None:
    result = normalize_user_input("在办公室里偷偷摸鱼")
    assert "office interior" in result.english
    assert "secretly slacking off at work" in result.english
    assert "slacking off at work" not in result.english.replace(
        "secretly slacking off at work", ""
    )


def test_normalize_sit_at_computer_working() -> None:
    result = normalize_user_input("坐在电脑前工作")
    assert "computer" in result.english
    assert "working at a computer" in result.english
    assert "slacking" not in result.english


def test_normalize_company_slacking_at_computer() -> None:
    result = normalize_user_input("公司里对着电脑摸鱼")
    assert "office" in result.english or "workplace" in result.english
    assert "computer" in result.english
    assert "slacking" in result.english
    assert "working at a computer" not in result.english


def test_normalize_normal_computer_work_not_slacking() -> None:
    for text in (
        "办公室里使用电脑工作",
        "坐在电脑前工作",
        "在办公桌前用电脑",
        "公司里对着电脑办公",
    ):
        result = normalize_user_input(text)
        assert "slacking" not in result.english, text
        assert "computer" in result.english, text
