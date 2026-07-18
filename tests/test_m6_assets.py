from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest

from dorofill.doropack import DoroPackError, DoroPackManager
from dorofill.paths import layout_for, resolve_install_root
from dorofill.registry import CharacterRegistry

REPO = Path(__file__).resolve().parents[1]


def _package(path: Path, character_id: str = "guest", version: str = "1.0.0", *, bad_sha: bool = False, extra: dict[str, bytes] | None = None) -> Path:
    character = json.loads(
        (REPO / "tests" / "fixtures" / "characters" / "demo_pup" / "character.json").read_text(
            encoding="utf-8"
        )
    )
    character["id"] = character_id
    character["display_name"] = "Guest"
    raw = (json.dumps(character, ensure_ascii=False) + "\n").encode()
    files = {"character.json": raw, **(extra or {})}
    manifest = {
        "schema_version": 1,
        "kind": "character",
        "character_id": character_id,
        "version": version,
        "model_dependencies": ["tiny-model"],
        "rights": {"source": "local test", "notice": "test only"},
        "files": [
            {"path": name, "size": len(data), "sha256": ("0" * 64 if bad_sha else hashlib.sha256(data).hexdigest())}
            for name, data in files.items()
        ],
    }
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        for name, data in files.items():
            zf.writestr(name, data)
    return path


def test_install_layout_is_explicit_and_writable(tmp_path: Path) -> None:
    assert resolve_install_root(tmp_path) == tmp_path.resolve()
    layout = layout_for(tmp_path)
    layout.ensure_writable_dirs()
    assert layout.builtin_characters.is_dir()
    assert layout.installed_characters.is_dir()
    assert (layout.models / "loras").is_dir()


def test_registry_builtin_priority(tmp_path: Path) -> None:
    builtin = tmp_path / "builtin"
    installed = tmp_path / "installed"
    (builtin / "doro").mkdir(parents=True)
    (installed / "copy").mkdir(parents=True)
    raw = (REPO / "characters" / "doro" / "character.json").read_bytes()
    (builtin / "doro" / "character.json").write_bytes(raw)
    (installed / "copy" / "character.json").write_bytes(raw)
    registry = CharacterRegistry()
    result = registry.load_roots([builtin, installed])
    assert registry.get("doro").package_dir == str((builtin / "doro").resolve())
    assert any("duplicate" in str(e) for e in result.errors)


def test_doropack_install_upgrade_reinstall_and_downgrade(tmp_path: Path) -> None:
    mgr = DoroPackManager(tmp_path / "installed", builtin_ids={"doro"})
    mgr.install(_package(tmp_path / "v1.doropack"))
    with pytest.raises(DoroPackError, match="confirmation"):
        mgr.install(tmp_path / "v1.doropack")
    mgr.install(tmp_path / "v1.doropack", confirm_reinstall=True)
    mgr.install(_package(tmp_path / "v2.doropack", version="1.1.0"))
    with pytest.raises(DoroPackError, match="downgrade"):
        mgr.install(_package(tmp_path / "old.doropack", version="1.0.0"))
    mgr.revalidate("guest")
    mgr.uninstall("guest")
    assert not (tmp_path / "installed" / "guest").exists()


@pytest.mark.parametrize("name", ["../escape.txt", "/absolute.txt", "C:/drive.txt"])
def test_doropack_rejects_unsafe_paths(tmp_path: Path, name: str) -> None:
    mgr = DoroPackManager(tmp_path / "installed")
    package = _package(tmp_path / "bad.doropack")
    with zipfile.ZipFile(package, "a") as zf:
        zf.writestr(name, b"bad")
    with pytest.raises(DoroPackError):
        mgr.inspect(package)


def test_doropack_rejects_bad_sha_and_models(tmp_path: Path) -> None:
    mgr = DoroPackManager(tmp_path / "installed")
    with pytest.raises(DoroPackError, match="SHA-256"):
        mgr.inspect(_package(tmp_path / "sha.doropack", bad_sha=True))
    with pytest.raises(DoroPackError, match="weights"):
        mgr.inspect(_package(tmp_path / "model.doropack", extra={"model.safetensors": b"x"}))


def test_builtin_cannot_be_overwritten_or_uninstalled(tmp_path: Path) -> None:
    mgr = DoroPackManager(tmp_path / "installed", builtin_ids={"doro"})
    with pytest.raises(DoroPackError, match="builtin"):
        mgr.install(_package(tmp_path / "doro.doropack", character_id="doro"))
    with pytest.raises(DoroPackError, match="builtin"):
        mgr.uninstall("doro")
