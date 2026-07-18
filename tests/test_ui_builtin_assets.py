"""设置页内置资产就绪：逻辑 ID 不展示，按真实文件解析。"""

from __future__ import annotations

import json
from pathlib import Path

from dorofill.app import build_app
from dorofill.character_config_io import (
    export_character_config,
    import_character_config,
)
from dorofill.inference.diffusers_lora import DiffusersPaths
from dorofill.registry import CharacterRegistry
from dorofill.ui_builtin_assets import (
    KIND_CHARACTER,
    KIND_CHECKPOINT,
    KIND_LORA,
    SOURCE_DIFFUSERS,
    SOURCE_MODELS_DIR,
    SOURCE_CHARACTER_PACKAGE,
    build_builtin_asset_rows,
    format_builtin_asset_status_html,
    resolve_character_base_asset,
    resolve_character_lora_asset,
)

REPO = Path(__file__).resolve().parents[1]
DORO_JSON = REPO / "characters" / "doro" / "character.json"
LORA_NAME = "doro_m4_v1_rank16_step1500.safetensors"
CKPT_NAME = "animagine-xl-4.0.safetensors"


def _write_character(
    root: Path,
    *,
    char_id: str = "doro",
    display_name: str = "Doro",
    lora_name: str = LORA_NAME,
    with_lora_file: bool = True,
    extra_catalog_noise: bool = False,
) -> Path:
    pkg = root / "characters" / char_id
    pkg.mkdir(parents=True)
    if with_lora_file:
        (pkg / lora_name).write_bytes(b"lora")
    data = json.loads(DORO_JSON.read_text(encoding="utf-8"))
    data["id"] = char_id
    data["display_name"] = display_name
    data["model"]["lora_path"] = lora_name
    data["model"]["lora_weight_name"] = lora_name
    if extra_catalog_noise:
        # Read-compat: character.json 仍可含 local_comfyui 逻辑 ID
        assert data["backends"]["local_comfyui"]["lora_asset_id"] == "doro-lora-v1"
        assert data["backends"]["local_comfyui"]["checkpoint_id"] == "animagine-xl-4"
    (pkg / "character.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return root / "characters"


def _load_pack(chars_root: Path, char_id: str = "doro"):
    reg = CharacterRegistry()
    reg.load(chars_root)
    return reg.get(char_id)


def test_logical_ids_never_appear_in_display_rows(tmp_path: Path) -> None:
    chars = _write_character(tmp_path, extra_catalog_noise=True)
    pack = _load_pack(chars)
    rows = build_builtin_asset_rows(
        pack,
        models_loras_dir=tmp_path / "loras",
        models_checkpoints_dir=tmp_path / "ckpts",
    )
    html = format_builtin_asset_status_html(rows)
    assert "doro-lora-v1" not in html
    assert "animagine-xl-4 ·" not in html
    assert ">animagine-xl-4<" not in html
    for row in rows:
        assert row.display_filename != "doro-lora-v1"
        assert row.display_filename != "animagine-xl-4"
        assert "doro-lora-v1" not in row.display_filename
        if row.kind == KIND_CHECKPOINT:
            assert row.display_filename == CKPT_NAME
            assert row.logical_id == "animagine-xl-4"
        if row.kind == KIND_LORA:
            assert row.display_filename == LORA_NAME
            assert row.logical_id == "doro-lora-v1"


def test_lora_ready_from_character_package(tmp_path: Path) -> None:
    chars = _write_character(tmp_path, with_lora_file=True)
    pack = _load_pack(chars)
    row = resolve_character_lora_asset(pack)
    assert row.ready is True
    assert row.source == SOURCE_CHARACTER_PACKAGE
    assert row.display_filename == LORA_NAME
    assert row.resolved_path is not None
    assert row.resolved_path.is_file()
    assert row.resolved_path.name == LORA_NAME


def test_lora_fallback_models_dir(tmp_path: Path) -> None:
    chars = _write_character(tmp_path, with_lora_file=False)
    pack = _load_pack(chars)
    loras = tmp_path / "models" / "loras"
    loras.mkdir(parents=True)
    (loras / LORA_NAME).write_bytes(b"lora")
    row = resolve_character_lora_asset(pack, models_loras_dir=loras)
    assert row.ready is True
    assert row.source == SOURCE_MODELS_DIR
    assert row.display_filename == LORA_NAME


def test_lora_missing_shows_real_filename_not_logical_id(tmp_path: Path) -> None:
    chars = _write_character(tmp_path, with_lora_file=False)
    pack = _load_pack(chars)
    row = resolve_character_lora_asset(
        pack, models_loras_dir=tmp_path / "empty_loras"
    )
    assert row.ready is False
    assert row.display_filename == LORA_NAME
    assert row.display_filename != "doro-lora-v1"


def test_checkpoint_prefers_diffusers_basename(tmp_path: Path) -> None:
    chars = _write_character(tmp_path)
    pack = _load_pack(chars)
    ckpt = tmp_path / "injected_base.safetensors"
    ckpt.write_bytes(b"ckpt")
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "model_index.json").write_text("{}", encoding="utf-8")
    paths = DiffusersPaths(checkpoint=ckpt, config_dir=cfg)
    row = resolve_character_base_asset(
        pack,
        diffusers_paths=paths,
        models_checkpoints_dir=tmp_path / "ckpts",
    )
    assert row.ready is True
    assert row.source == SOURCE_DIFFUSERS
    assert row.display_filename == "injected_base.safetensors"
    assert "animagine-xl-4" not in row.display_filename


def test_checkpoint_models_dir_candidates_when_no_diffusers(tmp_path: Path) -> None:
    chars = _write_character(tmp_path)
    pack = _load_pack(chars)
    ckpts = tmp_path / "models" / "checkpoints"
    ckpts.mkdir(parents=True)
    alias = "animagineXL40_v4Opt.safetensors"
    (ckpts / alias).write_bytes(b"ckpt")
    row = resolve_character_base_asset(
        pack,
        diffusers_paths=None,
        models_checkpoints_dir=ckpts,
    )
    assert row.ready is True
    assert row.source == SOURCE_MODELS_DIR
    assert row.display_filename == alias
    assert row.display_filename != "animagine-xl-4"


def test_checkpoint_missing_shows_real_candidate_not_logical_id(
    tmp_path: Path,
) -> None:
    chars = _write_character(tmp_path)
    pack = _load_pack(chars)
    ckpts = tmp_path / "models" / "checkpoints"
    ckpts.mkdir(parents=True)
    row = resolve_character_base_asset(
        pack,
        diffusers_paths=None,
        models_checkpoints_dir=ckpts,
    )
    assert row.ready is False
    assert row.display_filename == CKPT_NAME
    assert row.logical_id == "animagine-xl-4"


def test_build_rows_only_current_character_assets(tmp_path: Path) -> None:
    chars = _write_character(tmp_path, char_id="doro", display_name="Doro")
    other = tmp_path / "characters" / "other"
    other.mkdir(parents=True)
    data = json.loads(DORO_JSON.read_text(encoding="utf-8"))
    data["id"] = "other"
    data["display_name"] = "Other"
    data["model"]["lora_path"] = "other.safetensors"
    (other / "character.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf-8"
    )
    (other / "other.safetensors").write_bytes(b"x")

    pack = _load_pack(chars, "doro")
    rows = build_builtin_asset_rows(pack)
    assert len(rows) == 3
    kinds = [r.kind for r in rows]
    assert kinds == [KIND_CHARACTER, KIND_LORA, KIND_CHECKPOINT]
    assert rows[0].display_filename == "Doro"
    assert rows[0].logical_id == "doro"
    assert all(r.logical_id != "other" for r in rows)
    assert all("other.safetensors" not in r.display_filename for r in rows)


def test_html_status_shows_three_lines(tmp_path: Path) -> None:
    chars = _write_character(tmp_path)
    pack = _load_pack(chars)
    ckpts = tmp_path / "ckpts"
    ckpts.mkdir()
    (ckpts / CKPT_NAME).write_bytes(b"ckpt")
    rows = build_builtin_asset_rows(
        pack, models_checkpoints_dir=ckpts
    )
    html = format_builtin_asset_status_html(rows)
    assert "当前角色" in html
    assert "Doro" in html
    assert LORA_NAME in html
    assert CKPT_NAME in html
    assert "已就绪" in html
    assert "doro-lora-v1" not in html
    assert ">animagine-xl-4<" not in html
    assert "animagine-xl-4 ·" not in html


def _collect_labels(block) -> list[str]:
    labels: list[str] = []

    def walk(node) -> None:
        label = getattr(node, "label", None)
        if isinstance(label, str) and label.strip():
            labels.append(label)
        for child in getattr(node, "children", None) or []:
            walk(child)

    walk(block)
    try:
        cfg = block.get_config_file() if hasattr(block, "get_config_file") else None
    except Exception:  # noqa: BLE001
        cfg = None
    if isinstance(cfg, dict):
        for comp in cfg.get("components", []) or []:
            props = comp.get("props") or {}
            for key in ("label", "value"):
                val = props.get(key)
                if isinstance(val, str) and val.strip():
                    labels.append(val)
    return labels


def test_build_app_removes_import_export_delete_controls(tmp_path: Path) -> None:
    chars = _write_character(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    demo = build_app(
        characters_root=chars,
        data_root=data,
        history_root=tmp_path / "history",
        resource_root=REPO,
        mock_force=True,
        demo_only=True,
        catalog_path=REPO / "config" / "model_catalog.json",
    )
    labels = _collect_labels(demo)
    joined = "\n".join(labels)
    for banned in (
        "刷新列表",
        "导出配置",
        "删除角色",
        "确认删除当前角色",
        "选择 character.json",
        "导入角色配置（JSON）",
        "覆盖已有角色",
        "ComfyUI",
        "Comfy",
    ):
        assert banned not in joined, f"unexpected UI label: {banned}"
    assert "打开 loras 文件夹" in joined or any(
        "loras" in x for x in labels
    )
    assert "打开 checkpoints 文件夹" in joined or any(
        "checkpoints" in x for x in labels
    )
    html = None
    for comp in getattr(demo, "blocks", {}).values() if hasattr(demo, "blocks") else []:
        val = getattr(comp, "value", None)
        if isinstance(val, str) and "dorofill-builtin-assets" in val:
            html = val
            break
    if html is None:
        found: list[str] = []

        def walk(node) -> None:
            val = getattr(node, "value", None)
            if isinstance(val, str) and "dorofill-builtin-assets" in val:
                found.append(val)
            for child in getattr(node, "children", None) or []:
                walk(child)

        walk(demo)
        html = found[0] if found else ""
    assert html
    assert "doro-lora-v1" not in html
    assert "当前角色" in html
    assert "Doro" in html
    assert LORA_NAME in html


def test_registry_and_character_config_io_still_work(tmp_path: Path) -> None:
    """底层 Registry / import-export API 不受 UI 清理影响。"""
    installed = tmp_path / "installed"
    exports = tmp_path / "exports"
    source = tmp_path / "guest.character.json"
    data = json.loads(DORO_JSON.read_text(encoding="utf-8"))
    data["id"] = "guest_demo"
    data["display_name"] = "Guest"
    source.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    dest = import_character_config(
        source, installed, builtin_ids={"doro"}, overwrite=False
    )
    assert dest.is_file()
    reg = CharacterRegistry()
    reg.load(installed)
    assert "guest_demo" in reg
    exported = export_character_config(reg.get("guest_demo"), exports)
    assert exported.is_file()


def test_build_app_still_loads_installed_user_character(tmp_path: Path) -> None:
    builtin = _write_character(tmp_path, char_id="doro")
    data_root = tmp_path / "data"
    installed = data_root / "characters" / "installed" / "guest"
    installed.mkdir(parents=True)
    data = json.loads(DORO_JSON.read_text(encoding="utf-8"))
    data["id"] = "guest"
    data["display_name"] = "Guest"
    data["model"]["lora_path"] = "guest.safetensors"
    (installed / "guest.safetensors").write_bytes(b"lora")
    (installed / "character.json").write_text(
        json.dumps(data, ensure_ascii=False), encoding="utf-8"
    )
    demo = build_app(
        characters_root=builtin,
        data_root=data_root,
        history_root=tmp_path / "history",
        resource_root=REPO,
        mock_force=True,
        demo_only=True,
    )
    assert any(
        getattr(c, "label", None) == "当前角色" for c in _iter_components(demo)
    )


def _iter_components(block):
    stack = [block]
    while stack:
        node = stack.pop()
        yield node
        stack.extend(getattr(node, "children", None) or [])
