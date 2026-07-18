"""Atomic settings store + deterministic diffusers path resolve."""

from __future__ import annotations

import json
from pathlib import Path

from dorofill.inference.diffusers_lora import DiffusersPaths
from dorofill.models import CharacterPackage
from dorofill.runtime.diffusers_paths_resolve import resolve_diffusers_paths
from dorofill.runtime.settings_store import (
    PRELOAD_MODEL_ON_STARTUP_KEY,
    load_runtime_settings,
    merge_runtime_settings,
    preload_enabled,
)


def _animagine_character(tmp_path: Path) -> CharacterPackage:
    data = {
        "schema_version": 1,
        "id": "demo",
        "display_name": "Demo",
        "model": {
            "base_model": "cagliostrolab/animagine-xl-4.0",
            "lora_path": "x.safetensors",
            "trigger_token": "t",
            "default_weight": 1.0,
        },
        "prompt": {
            "template": "{trigger}, {base_prompt}, {user_prompt}",
            "base_prompt": "a creature",
            "negative_prompt": "bad",
        },
        "capabilities": {"text_to_image": True},
        "backends": {
            "local_comfyui": {
                "workflow": "workflows/sdxl_lora.json",
                "checkpoint_id": "animagine-xl-4",
                "lora_asset_id": "doro-lora-v1",
            }
        },
    }
    return CharacterPackage.from_json_dict(data, package_dir=str(tmp_path))


def test_merge_preserves_unknown_keys(tmp_path: Path) -> None:
    path = tmp_path / "runtime_settings.json"
    path.write_text(
        json.dumps({"local_engine": "diffusers", "custom_flag": 123}),
        encoding="utf-8",
    )
    out = merge_runtime_settings(
        path,
        {PRELOAD_MODEL_ON_STARTUP_KEY: False, "local_engine": "diffusers"},
    )
    assert out["custom_flag"] == 123
    assert out[PRELOAD_MODEL_ON_STARTUP_KEY] is False
    reloaded = load_runtime_settings(path)
    assert reloaded["custom_flag"] == 123


def test_preload_default_true() -> None:
    assert preload_enabled({}) is True
    assert preload_enabled({PRELOAD_MODEL_ON_STARTUP_KEY: False}) is False


def test_explicit_paths_win(tmp_path: Path) -> None:
    ckpt = tmp_path / "a.safetensors"
    ckpt.write_bytes(b"x")
    cfg = tmp_path / "cfg"
    cfg.mkdir()
    (cfg / "model_index.json").write_text("{}", encoding="utf-8")
    explicit = DiffusersPaths(checkpoint=ckpt, config_dir=cfg)
    result = resolve_diffusers_paths(
        data_root=tmp_path,
        explicit=explicit,
    )
    assert result.reason == "explicit"
    assert result.paths is not None
    assert result.paths.checkpoint == ckpt


def test_ambiguous_configs_not_auto_selected(tmp_path: Path) -> None:
    models = tmp_path / "models"
    ckpt_dir = models / "checkpoints"
    cfg_root = models / "diffusers-configs"
    ckpt_dir.mkdir(parents=True)
    cfg_root.mkdir(parents=True)
    ckpt = ckpt_dir / "animagine-xl-4.0.safetensors"
    ckpt.write_bytes(b"x")
    for name in ("stable-diffusion-xl-a", "stable-diffusion-xl-b"):
        d = cfg_root / name
        d.mkdir()
        (d / "model_index.json").write_text("{}", encoding="utf-8")

    result = resolve_diffusers_paths(
        data_root=tmp_path,
        character=_animagine_character(tmp_path),
    )
    assert result.paths is None
    assert result.reason == "config_ambiguous"
    assert len(result.candidates) >= 2


def test_unique_config_discovered(tmp_path: Path) -> None:
    models = tmp_path / "models"
    ckpt_dir = models / "checkpoints"
    cfg_root = models / "diffusers-configs"
    ckpt_dir.mkdir(parents=True)
    cfg_root.mkdir(parents=True)
    ckpt = ckpt_dir / "animagine-xl-4.0.safetensors"
    ckpt.write_bytes(b"x")
    cfg = cfg_root / "stable-diffusion-xl-base"
    cfg.mkdir()
    (cfg / "model_index.json").write_text("{}", encoding="utf-8")

    result = resolve_diffusers_paths(
        data_root=tmp_path,
        character=_animagine_character(tmp_path),
    )
    assert result.reason == "discovered"
    assert result.paths is not None
    assert result.paths.config_dir.resolve() == cfg.resolve()


def test_closing_preload_setting_does_not_release(tmp_path: Path) -> None:
    """Service helper: toggling preload flag is settings-only (no release)."""
    from dorofill.generation import GenerationService
    from dorofill.registry import CharacterRegistry
    from tests.test_pipeline_runtime_preload import _FakeTorch, _make_paths
    from dorofill.inference.diffusers_lora import DiffusersLoraSession

    paths = _make_paths(tmp_path)
    pipes: list[object] = []

    def loader(*_a: object, **_k: object) -> object:
        from tests.test_pipeline_runtime_preload import _FakePipe

        p = _FakePipe(label="keep")
        pipes.append(p)
        return p

    session = DiffusersLoraSession(
        paths, pipeline_loader=loader, torch_module=_FakeTorch()
    )
    registry = CharacterRegistry()
    # minimal: load real characters if present, else skip
    repo_chars = Path(__file__).resolve().parents[1] / "characters"
    if not (repo_chars / "doro").is_dir():
        return
    registry.load(repo_chars)
    service = GenerationService(
        registry,
        mock_force=False,
        diffusers_paths=paths,
        diffusers_session=session,
    )
    assert service.pipeline_runtime is not None
    service.pipeline_runtime.ensure_ready()
    attached = session.get_attached_pipeline()
    assert attached is not None
    # Simulate settings toggle only (app layer); must not call release.
    merge_runtime_settings(
        tmp_path / "runtime_settings.json",
        {PRELOAD_MODEL_ON_STARTUP_KEY: False},
    )
    assert session.get_attached_pipeline() is attached
    assert service.pipeline_runtime.snapshot().target_ready is True
