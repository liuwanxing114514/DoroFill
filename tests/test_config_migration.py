"""M2.6: migrate_runtime_settings + LocalEngine.parse comfy → diffusers."""

from __future__ import annotations

import logging

import pytest

from dorofill.runtime.config_migration import (
    DEPRECATED_COMFY_KEYS,
    migrate_runtime_settings,
    strip_comfy_fields_for_save,
)
from dorofill.runtime.local_engine import LocalEngine


@pytest.mark.parametrize(
    "raw",
    [
        "comfy",
        "Comfy",
        "comfyui",
        "local_comfyui",
        LocalEngine.DIFFUSERS,
        "diffusers",
    ],
)
def test_local_engine_parse_comfy_migrates_to_diffusers(raw: object) -> None:
    assert LocalEngine.parse(raw) is LocalEngine.DIFFUSERS  # type: ignore[arg-type]


def test_local_engine_parse_unknown_raises() -> None:
    with pytest.raises(ValueError, match="unknown local engine"):
        LocalEngine.parse("not-an-engine")


def test_migrate_runtime_settings_drops_comfy_keys(
    caplog: pytest.LogCaptureFixture,
) -> None:
    raw = {
        "comfy_url": "http://127.0.0.1:8188",
        "workflow_path": "workflows/x.json",
        "comfy_models_dir": "C:/ComfyUI/models",
        "comfy_loras_dir": "C:/ComfyUI/models/loras",
        "comfy_checkpoints_dir": "C:/ComfyUI/models/checkpoints",
        "comfyui_url": "http://old",
        "comfy": True,
        "local_engine": "comfy",
        "hf_token_present": True,
        "default_mode": "auto",
    }
    with caplog.at_level(logging.WARNING):
        cleaned = migrate_runtime_settings(raw)
    assert cleaned["local_engine"] == "diffusers"
    assert cleaned["hf_token_present"] is True
    assert cleaned["default_mode"] == "auto"
    for key in DEPRECATED_COMFY_KEYS:
        assert key not in cleaned
    assert any("ignoring deprecated Comfy fields" in r.message for r in caplog.records)
    # Input dict must not be mutated.
    assert "comfy_url" in raw
    assert raw["local_engine"] == "comfy"


def test_migrate_runtime_settings_invalid_engine_defaults_to_diffusers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        cleaned = migrate_runtime_settings({"local_engine": "legacy-vulkan"})
    assert cleaned["local_engine"] == "diffusers"
    assert any("invalid local_engine" in r.message for r in caplog.records)


def test_migrate_runtime_settings_empty_and_none() -> None:
    assert migrate_runtime_settings(None) == {}
    assert migrate_runtime_settings({}) == {}


def test_strip_comfy_fields_for_save() -> None:
    cleaned = strip_comfy_fields_for_save(
        {
            "comfy_url": "http://x",
            "comfy_extra": "should_go",
            "local_engine": "comfyui",
            "keep": 1,
        }
    )
    assert cleaned == {"local_engine": "diffusers", "keep": 1}
    assert "comfy_extra" not in cleaned
    assert "comfy_url" not in cleaned
