"""LoRA → 角色配置自动匹配。"""

from __future__ import annotations

import json
import struct
from pathlib import Path

from dorofill.character_match import (
    GENERIC_MATCH_MESSAGE_ZH,
    LoraMatchEvidence,
    MatchConfidence,
    MatchMethod,
    build_match_evidence_for_lora_file,
    match_character_for_lora,
    resolve_prompt_character,
)
from dorofill.generic_character import GENERIC_CHARACTER_ID
from dorofill.lora_metadata import (
    extract_trigger_candidates,
    read_safetensors_metadata,
)
from dorofill.prompt import PromptBuilder
from dorofill.registry import CharacterRegistry

REPO = Path(__file__).resolve().parents[1]
CHARACTERS = REPO / "characters"
DORO_LORA = CHARACTERS / "doro" / "doro_m4_v1_rank16_step1500.safetensors"


def _registry() -> CharacterRegistry:
    reg = CharacterRegistry()
    reg.load(CHARACTERS)
    return reg


def test_doro_lora_matches_via_trigger_metadata() -> None:
    reg = _registry()
    assert DORO_LORA.is_file()
    meta = read_safetensors_metadata(DORO_LORA)
    assert meta
    triggers = extract_trigger_candidates(meta)
    assert any(t.casefold() == "drx_doro" for t in triggers)

    # 改名文件：仅凭 metadata trigger 仍应匹配
    evidence = LoraMatchEvidence(
        filename="renamed_custom_v9.safetensors",
        path=str(DORO_LORA),
        trigger_words=triggers,
    )
    result = match_character_for_lora(reg.list_characters(), evidence)
    assert result.apply_character_config
    assert result.character_id == "doro"
    assert result.method is MatchMethod.TRIGGER
    assert result.confidence is MatchConfidence.HIGH


def test_build_evidence_from_real_lora_file() -> None:
    reg = _registry()
    evidence = build_match_evidence_for_lora_file(DORO_LORA)
    result = match_character_for_lora(reg.list_characters(), evidence)
    assert result.character_id == "doro"
    assert result.apply_character_config


def test_filename_full_word_matches() -> None:
    reg = _registry()
    # 使用不含 alias 列表中独立 token 的文件名时，走完整词规则
    # （doro_m4… 会先被 alias 命中，这是更高优先级，属预期）
    result_alias = match_character_for_lora(
        reg.list_characters(),
        LoraMatchEvidence(filename="doro_m4_v1_rank16_step1500.safetensors"),
    )
    assert result_alias.character_id == "doro"
    assert result_alias.apply_character_config
    assert result_alias.method in {
        MatchMethod.ALIAS,
        MatchMethod.FILENAME_FULL_WORD,
    }

    # 仅 filename_tokens 命中：构造只含完整词、且通过 filename 路径的证据
    # 清空 alias 干扰：用 character_id 精确以外的专属 token 场景由配置保证
    from dorofill.models import CharacterPackage

    only_file = CharacterPackage.from_json_dict(
        {
            "schema_version": 1,
            "id": "fileonly",
            "display_name": "FileOnly",
            "model": {
                "base_model": "x",
                "lora_path": "x.safetensors",
                "trigger_token": "drx_fileonly_unique",
                "default_weight": 0.8,
            },
            "prompt": {
                "template": "{trigger}, {base_prompt}, {user_prompt}, {action}, {emotion}",
                "base_prompt": "x",
                "negative_prompt": "text",
            },
            "capabilities": {"text_to_image": True},
            "backends": {},
            "matching": {
                "aliases": [],
                "filename_tokens": ["fileonlypack"],
                "trigger_words": ["drx_fileonly_unique"],
            },
        }
    )
    result = match_character_for_lora(
        [only_file],
        LoraMatchEvidence(filename="fileonlypack_rank16.safetensors"),
    )
    assert result.method is MatchMethod.FILENAME_FULL_WORD
    assert result.character_id == "fileonly"
    assert result.apply_character_config


def test_fuzzy_filename_does_not_high_confidence_apply() -> None:
    reg = _registry()
    # superdoro：含子串 doro，但完整词 token 是 superdoro，不得高置信启用
    result = match_character_for_lora(
        reg.list_characters(),
        LoraMatchEvidence(filename="superdoro_style_mix_v2.safetensors"),
    )
    assert result.method is MatchMethod.FILENAME_FUZZY
    assert result.confidence is MatchConfidence.LOW
    assert result.apply_character_config is False
    assert GENERIC_MATCH_MESSAGE_ZH in result.message_zh


def test_unknown_lora_uses_generic_without_doro_constraints() -> None:
    reg = _registry()
    result = match_character_for_lora(
        reg.list_characters(),
        LoraMatchEvidence(filename="totally_unknown_style_v1.safetensors"),
    )
    assert result.method is MatchMethod.GENERIC
    assert result.apply_character_config is False
    assert result.message_zh == GENERIC_MATCH_MESSAGE_ZH

    pack = resolve_prompt_character(result, reg.list_characters())
    assert pack.id == GENERIC_CHARACTER_ID
    built = PromptBuilder.build(
        pack,
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action="无指定动作",
    )
    assert "pink hair tuft" not in built.positive
    assert "four legs" not in built.positive
    assert "human fingers" not in built.negative
    assert "humanoid" not in built.negative
    # 通用场景映射仍可用
    assert "office interior" in built.positive or "secretly slacking" in built.positive


def test_manual_override_wins_over_auto() -> None:
    reg = _registry()
    result = match_character_for_lora(
        reg.list_characters(),
        LoraMatchEvidence(
            filename="totally_unknown_style_v1.safetensors",
            trigger_words=(),
            manual_character_id="doro",
        ),
    )
    assert result.method is MatchMethod.MANUAL
    assert result.character_id == "doro"
    assert result.apply_character_config


def test_second_character_matching_from_config_only() -> None:
    """新增角色只需 character.json matching，无需改匹配器。"""
    from dorofill.models import CharacterPackage

    blob = CharacterPackage.from_json_dict(
        {
            "schema_version": 1,
            "id": "blobbo",
            "display_name": "Blobbo",
            "model": {
                "base_model": "x",
                "lora_path": "blob.safetensors",
                "trigger_token": "drx_blobbo",
                "default_weight": 0.8,
            },
            "prompt": {
                "template": "{trigger}, {base_prompt}, {user_prompt}, {action}, {emotion}",
                "base_prompt": "a blue blob",
                "negative_prompt": "text",
            },
            "capabilities": {"text_to_image": True},
            "backends": {},
            "matching": {
                "aliases": ["blobbo"],
                "filename_tokens": ["blobbo"],
                "trigger_words": ["drx_blobbo"],
            },
        }
    )
    result = match_character_for_lora(
        [blob],
        LoraMatchEvidence(trigger_words=("drx_blobbo",), filename="x.safetensors"),
    )
    assert result.character_id == "blobbo"
    assert result.method is MatchMethod.TRIGGER


def test_matching_field_optional_on_old_packages() -> None:
    from dorofill.models import CharacterPackage

    pack = CharacterPackage.from_json_dict(
        {
            "schema_version": 1,
            "id": "plain",
            "display_name": "Plain",
            "model": {
                "base_model": "x",
                "lora_path": "p.safetensors",
                "trigger_token": "drx_plain",
                "default_weight": 0.8,
            },
            "prompt": {
                "template": "{trigger}, {base_prompt}, {user_prompt}, {action}, {emotion}",
                "base_prompt": "plain",
                "negative_prompt": "text",
            },
            "capabilities": {"text_to_image": True},
            "backends": {},
        }
    )
    assert pack.matching.aliases == []
    assert pack.matching.filename_tokens == []


def test_write_minimal_safetensors_metadata_roundtrip(tmp_path: Path) -> None:
    """不依赖 safetensors 包：header 解析可用。"""
    meta = {"ss_tag_frequency": json.dumps({"standard": {"drx_demo": 3}})}
    header = {"__metadata__": meta, "w": {"dtype": "F16", "shape": [1], "data_offsets": [0, 2]}}
    raw = json.dumps(header).encode("utf-8")
    path = tmp_path / "demo.safetensors"
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(raw)))
        fh.write(raw)
        fh.write(b"\x00\x00")
    loaded = read_safetensors_metadata(path)
    assert "ss_tag_frequency" in loaded
    assert "drx_demo" in extract_trigger_candidates(loaded)
