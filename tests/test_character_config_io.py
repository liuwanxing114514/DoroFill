from __future__ import annotations

import json
from pathlib import Path

import pytest

from dorofill.character_config_io import (
    CharacterConfigError,
    export_character_config,
    import_character_config,
    uninstall_character_config,
)
from dorofill.registry import CharacterRegistry

REPO = Path(__file__).resolve().parents[1]
DORO_JSON = REPO / "characters" / "doro" / "character.json"


def _guest_payload() -> dict:
    data = json.loads(DORO_JSON.read_text(encoding="utf-8"))
    data["id"] = "guest_demo"
    data["display_name"] = "Guest Demo"
    return data


def test_import_export_roundtrip(tmp_path: Path) -> None:
    installed = tmp_path / "installed"
    exports = tmp_path / "exports"
    source = tmp_path / "guest.character.json"
    source.write_text(json.dumps(_guest_payload(), ensure_ascii=False), encoding="utf-8")

    dest = import_character_config(
        source, installed, builtin_ids={"doro"}, overwrite=False
    )
    assert dest == installed / "guest_demo" / "character.json"
    assert dest.is_file()

    reg = CharacterRegistry()
    reg.load(installed)
    exported = export_character_config(reg.get("guest_demo"), exports)
    assert exported.is_file()
    assert exported.name == "guest_demo.character.json"
    again = json.loads(exported.read_text(encoding="utf-8"))
    assert again["id"] == "guest_demo"
    assert again["model"]["trigger_token"] == "drx_doro"


def test_import_rejects_builtin_overwrite(tmp_path: Path) -> None:
    source = tmp_path / "doro.json"
    source.write_bytes(DORO_JSON.read_bytes())
    with pytest.raises(CharacterConfigError, match="内置"):
        import_character_config(
            source, tmp_path / "installed", builtin_ids={"doro"}, overwrite=True
        )


def test_import_requires_overwrite_when_exists(tmp_path: Path) -> None:
    installed = tmp_path / "installed"
    source = tmp_path / "guest.json"
    source.write_text(json.dumps(_guest_payload(), ensure_ascii=False), encoding="utf-8")
    import_character_config(source, installed, builtin_ids={"doro"}, overwrite=False)
    with pytest.raises(CharacterConfigError, match="确认覆盖"):
        import_character_config(source, installed, builtin_ids={"doro"}, overwrite=False)
    import_character_config(source, installed, builtin_ids={"doro"}, overwrite=True)


def test_uninstall_user_config(tmp_path: Path) -> None:
    installed = tmp_path / "installed"
    source = tmp_path / "guest.json"
    source.write_text(json.dumps(_guest_payload(), ensure_ascii=False), encoding="utf-8")
    import_character_config(source, installed, builtin_ids={"doro"}, overwrite=False)
    uninstall_character_config("guest_demo", installed, builtin_ids={"doro"})
    assert not (installed / "guest_demo").exists()
    with pytest.raises(CharacterConfigError, match="内置"):
        uninstall_character_config("doro", installed, builtin_ids={"doro"})
