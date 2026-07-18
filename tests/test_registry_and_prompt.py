"""Unit tests: character discovery, validation, and prompt building (no GPU)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from dorofill.models import CharacterPackage
from dorofill.prompt import PromptBuilder
from dorofill.registry import CharacterRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
CHARACTERS_ROOT = REPO_ROOT / "characters"
FIXTURE_PUP = REPO_ROOT / "tests" / "fixtures" / "characters" / "demo_pup"


@pytest.fixture
def registry() -> CharacterRegistry:
    reg = CharacterRegistry()
    result = reg.load(CHARACTERS_ROOT)
    assert not result.errors, [str(e) for e in result.errors]
    return reg


def test_discover_builtin_doro_without_hardcoding(registry: CharacterRegistry) -> None:
    ids = registry.ids()
    assert "doro" in ids
    assert "demo_pup" not in ids

    doro = registry.get("doro")
    assert doro.display_name == "Doro"
    assert doro.backends.local_comfyui is not None


def test_doro_v1_release_metadata_is_pinned(registry: CharacterRegistry) -> None:
    doro = registry.get("doro")
    assert doro.model.base_model_revision == "2b7c1b397761bf5bd3cc42e5b39ec99314a75a96"
    assert doro.model.lora_path == "doro_m4_v1_rank16_step1500.safetensors"
    assert doro.model.lora_size_bytes == 85_439_124
    assert doro.model.lora_sha256 == "d7366dabecc111aff074e44d264d326f9e0b5f3a79198ee93e1399d54e40c1c0"
    assert doro.model.trigger_token == "drx_doro"
    assert doro.model.default_weight == 1.0
    assert doro.defaults.sampler == "Euler a"
    assert doro.distribution.status == "public_noncommercial_distribution"
    assert doro.distribution.license_cleared is True


def test_prompt_builder_uses_character_config(registry: CharacterRegistry) -> None:
    doro = registry.get("doro")
    built = PromptBuilder.build(
        doro,
        user_input="holding a coffee cup",
        emotion="开心",
        action="上班",
    )
    assert built.character_id == "doro"
    assert "drx_doro" in built.positive
    assert "pink hair tuft" in built.positive
    assert "fluffy pink hair" not in built.positive
    assert "holding a coffee cup" in built.positive
    assert "happy expression" in built.positive
    assert "working in an office" in built.positive
    assert "watermark" in built.negative
    # no empty comma segments
    assert ", ," not in built.positive


def test_prompt_builder_second_character_differs(tmp_path: Path) -> None:
    """第二角色仅作测试夹具，不随产品内置分发。"""
    root = tmp_path / "chars"
    (root / "demo_pup").mkdir(parents=True)
    (root / "demo_pup" / "character.json").write_text(
        (FIXTURE_PUP / "character.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    reg = CharacterRegistry()
    reg.load(root)
    pup = reg.get("demo_pup")
    built = PromptBuilder.build(
        pup,
        user_input="on a sofa",
        emotion="困倦",
        action="摇尾巴",
    )
    assert built.character_id == "demo_pup"
    assert "drx_demo_pup" in built.positive
    assert "blue scarf" in built.positive
    assert "sleepy droopy eyes" in built.positive
    assert "wagging its tail" in built.positive
    assert "drx_doro" not in built.positive


def test_prompt_builder_omits_empty_fields(registry: CharacterRegistry) -> None:
    doro = registry.get("doro")
    built = PromptBuilder.build(doro, user_input="", emotion=None, action=None)
    assert built.positive.startswith("drx_doro,")
    assert "happy" not in built.positive
    assert built.positive.count(",,") == 0


def test_bad_json_is_skipped_with_readable_error(tmp_path: Path) -> None:
    """坏包跳过；好包仍可发现；错误信息含 path。"""
    mixed = tmp_path / "mixed"
    mixed.mkdir()

    good = mixed / "ok"
    good.mkdir()
    (good / "character.json").write_text(
        (FIXTURE_PUP / "character.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    # broken JSON
    broken = mixed / "broken"
    broken.mkdir()
    (broken / "character.json").write_text("{not json", encoding="utf-8")
    # invalid schema
    invalid = mixed / "invalid"
    invalid.mkdir()
    (invalid / "character.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "id": "BAD ID",
                "display_name": "X",
                "model": {
                    "base_model": "m",
                    "trigger_token": "t",
                    "lora_path": None,
                    "lora_repo": None,
                },
                "prompt": {
                    "template": "{trigger}, {unknown}",
                    "base_prompt": "b",
                },
                "capabilities": {"text_to_image": True},
                "backends": {},
            }
        ),
        encoding="utf-8",
    )

    result = CharacterRegistry.discover(mixed)
    assert "demo_pup" in result.characters
    assert len(result.errors) >= 2
    messages = " | ".join(str(e) for e in result.errors)
    assert "invalid JSON" in messages
    assert "validation failed" in messages
    assert "path=" in messages


def test_duplicate_id_skips_second(tmp_path: Path) -> None:
    root = tmp_path / "chars"
    a = root / "a"
    b = root / "b"
    a.mkdir(parents=True)
    b.mkdir(parents=True)
    payload = json.loads((FIXTURE_PUP / "character.json").read_text(encoding="utf-8"))
    (a / "character.json").write_text(json.dumps(payload), encoding="utf-8")
    (b / "character.json").write_text(json.dumps(payload), encoding="utf-8")
    result = CharacterRegistry.discover(root)
    assert list(result.characters) == ["demo_pup"]
    assert any("duplicate character id" in str(e) for e in result.errors)


def test_json_schema_exportable() -> None:
    schema = CharacterPackage.json_schema()
    assert schema["title"] == "DoroFillCharacterPackage"
    assert "properties" in schema
    assert "id" in schema["properties"]
    assert "backends" in schema["properties"]


def test_get_unknown_character_raises(registry: CharacterRegistry) -> None:
    with pytest.raises(KeyError, match="unknown character_id"):
        registry.get("no_such_character")
