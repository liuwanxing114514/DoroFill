"""Character Prompt Refinement：Doro 外观语义 + 配置化（无代码硬编码角色事实）。"""

from __future__ import annotations

from pathlib import Path

from dorofill.models import CharacterPackage
from dorofill.prompt import PromptBuilder
from dorofill.prompt_presentation import build_prompt_tags_zh
from dorofill.registry import CharacterRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
CHARACTERS_ROOT = REPO_ROOT / "characters"
FIXTURE_PUP = REPO_ROOT / "tests" / "fixtures" / "characters" / "demo_pup"


def test_doro_base_prompt_uses_pink_hair_tuft_not_human_hair() -> None:
    reg = CharacterRegistry()
    reg.load(CHARACTERS_ROOT)
    doro = reg.get("doro")
    assert "fluffy pink hair" not in doro.prompt.base_prompt
    assert "pink hair tuft" in doro.prompt.base_prompt
    built = PromptBuilder.build(
        doro,
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action="无指定动作",
    )
    assert "pink hair tuft" in built.positive
    assert "fluffy pink hair" not in built.positive
    assert built.positive.startswith("drx_doro, a small white quadrupedal")


def test_doro_negative_head_stability_only_on_doro() -> None:
    reg = CharacterRegistry()
    reg.load(CHARACTERS_ROOT)
    doro = reg.get("doro")
    for tag in (
        "messy hair",
        "distorted hair",
        "fused hair",
        "misshapen head",
    ):
        assert tag in doro.prompt.negative_prompt

    pup_reg = CharacterRegistry()
    pup_reg.load(FIXTURE_PUP.parent)
    pup = pup_reg.get("demo_pup")
    for tag in ("messy hair", "distorted hair", "fused hair", "misshapen head"):
        assert tag not in pup.prompt.negative_prompt
    assert "pink hair tuft" not in pup.prompt.base_prompt


def test_appearance_labels_come_from_character_config() -> None:
    reg = CharacterRegistry()
    reg.load(CHARACTERS_ROOT)
    doro = reg.get("doro")
    labels = tuple(
        (item.match, item.label_zh) for item in doro.prompt.appearance_labels_zh
    )
    presentation = tuple(
        (item.match, item.category, item.label_zh)
        for item in doro.prompt.presentation_labels_zh
    )
    assert ("pink hair tuft", "粉色毛簇") in labels
    assert ("four legs", "morphology", "非人形") in presentation
    built = PromptBuilder.build(
        doro, user_input="草地上开心地打滚", emotion="开心", action="打滚"
    )
    tags = build_prompt_tags_zh(
        display_name=doro.display_name,
        final_positive=built.positive,
        matched_hits=built.matched_hits,
        template_tags=built.template_tags,
        emotion_key=built.emotion_key,
        action_key=built.action_key,
        appearance_labels=labels,
        presentation_labels=presentation,
    )
    assert "粉色毛簇" in tags["character"]
    assert "粉色蓬松头发" not in tags["character"]
    assert "四足" in tags["morphology"]
    assert "非人形" in tags["morphology"]
    assert "全身" in tags["composition"]


def test_appearance_labels_optional_default_empty() -> None:
    """旧角色包无 appearance_labels_zh 仍可加载。"""
    raw = {
        "schema_version": 1,
        "id": "mini_creature",
        "display_name": "Mini",
        "model": {
            "base_model": "cagliostrolab/animagine-xl-4.0",
            "lora_path": "placeholder.safetensors",
            "trigger_token": "drx_mini",
            "default_weight": 0.8,
        },
        "prompt": {
            "template": "{trigger}, {base_prompt}, {user_prompt}, {action}, {emotion}",
            "base_prompt": "a tiny blue blob creature",
            "negative_prompt": "text, watermark",
        },
        "capabilities": {"text_to_image": True},
        "backends": {},
    }
    pack = CharacterPackage.from_json_dict(raw)
    assert pack.prompt.appearance_labels_zh == []
    built = PromptBuilder.build(pack, user_input="hello", emotion=None, action=None)
    assert "tiny blue blob" in built.positive
    tags = build_prompt_tags_zh(
        display_name=pack.display_name,
        final_positive=built.positive,
        appearance_labels=(),
    )
    assert tags["character"] == ["Mini"]


def test_no_character_id_branch_in_prompt_builder_path() -> None:
    """第二角色无需改 PromptBuilder：仅换配置即可拼装。"""
    import inspect

    from dorofill import prompt as prompt_mod

    source = inspect.getsource(prompt_mod.PromptBuilder.build)
    assert 'character_id == "doro"' not in source
    assert '== "doro"' not in source


def test_unadapted_character_does_not_inherit_doro_constraints() -> None:
    """未适配角色：可 Preview/拼装，但不继承四足/非人形/粉色毛簇/禁手指。"""
    pup_reg = CharacterRegistry()
    pup_reg.load(FIXTURE_PUP.parent)
    pup = pup_reg.get("demo_pup")
    assert pup.prompt.appearance_labels_zh == []
    assert pup.prompt.presentation_labels_zh == []

    built = PromptBuilder.build(
        pup,
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action="无指定动作",
    )
    assert built.positive
    assert built.negative
    assert "four legs" not in built.positive
    assert "pink hair tuft" not in built.positive
    assert "human hands" not in built.negative
    assert "humanoid" not in built.negative
    assert built.template_tags == ()

    tags = build_prompt_tags_zh(
        display_name=pup.display_name,
        final_positive=built.positive,
        matched_hits=built.matched_hits,
        template_tags=built.template_tags,
        emotion_key=built.emotion_key,
        action_key=built.action_key,
        appearance_labels=(),
        presentation_labels=(),
    )
    assert tags["character"] == ["Demo Pup"]
    assert tags["morphology"] == []
    assert tags["composition"] == []
    assert "粉色毛簇" not in tags["character"]
    assert "四足" not in (tags["morphology"] or [])
    assert "非人形" not in (tags["morphology"] or [])
    # 通用场景映射仍可用
    assert "办公室" in tags["scene"] or "偷偷摸鱼" in tags["activity"]


def test_adding_presentation_config_needs_no_prompt_builder_change() -> None:
    """补充角色配置即可获得专属优化，无需改 PromptBuilder。"""
    raw = {
        "schema_version": 1,
        "id": "adapted_blob",
        "display_name": "Blob",
        "model": {
            "base_model": "cagliostrolab/animagine-xl-4.0",
            "lora_path": "placeholder.safetensors",
            "trigger_token": "drx_blob",
            "default_weight": 0.8,
        },
        "prompt": {
            "template": "{trigger}, {base_prompt}, {user_prompt}, {action}, {emotion}, full body",
            "base_prompt": "a shiny blue blob creature",
            "negative_prompt": "text, watermark",
            "appearance_labels_zh": [
                {"match": "shiny blue", "label_zh": "闪亮蓝色生物"}
            ],
            "presentation_labels_zh": [
                {
                    "match": "full body",
                    "category": "composition",
                    "label_zh": "全身",
                }
            ],
        },
        "capabilities": {"text_to_image": True},
        "backends": {},
    }
    pack = CharacterPackage.from_json_dict(raw)
    built = PromptBuilder.build(pack, user_input="草地", emotion=None, action=None)
    assert "full body" in built.positive
    assert "full body" in built.template_tags
    tags = build_prompt_tags_zh(
        display_name=pack.display_name,
        final_positive=built.positive,
        matched_hits=built.matched_hits,
        template_tags=built.template_tags,
        appearance_labels=tuple(
            (i.match, i.label_zh) for i in pack.prompt.appearance_labels_zh
        ),
        presentation_labels=tuple(
            (i.match, i.category, i.label_zh)
            for i in pack.prompt.presentation_labels_zh
        ),
    )
    assert "闪亮蓝色生物" in tags["character"]
    assert tags["composition"] == ["全身"]
    assert tags["morphology"] == []
