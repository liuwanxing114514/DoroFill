"""UI local-engine helpers: Diffusers-only weight guard + build_app (M2.6)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from dorofill import ui_local_engine as ui_le
from dorofill.app import build_app
from dorofill.generation import GenerateRequest, GenerationService
from dorofill.inference.diffusers_lora import DiffusersPaths
from dorofill.registry import CharacterRegistry
from dorofill.runtime.local_engine import LocalEngine
from dorofill.runtime.modes import RuntimeMode
from dorofill.ui_local_engine import validate_ui_lora_weight_for_engine
from dorofill.windows_launcher import _close_demo

REPO_ROOT = Path(__file__).resolve().parents[1]


class RecordingSession:
    def __init__(self) -> None:
        self.release_calls = 0
        self.generate_calls: list[Any] = []
        self.pipeline_loaded = False
        self.pipeline_load_count = 0
        self.lora_loaded = False
        self.lora_enabled = False
        self.lora_path: Path | None = None

    def ensure_pipeline(self) -> None:
        if not self.pipeline_loaded:
            self.pipeline_load_count += 1
            self.pipeline_loaded = True

    def load_lora(self, lora_path: Path | str, *, adapter_name: str | None = None) -> None:
        path = Path(lora_path).resolve()
        self.ensure_pipeline()
        self.lora_path = path
        self.lora_loaded = True
        self.lora_enabled = True

    def unload_lora(self) -> None:
        self.lora_loaded = False
        self.lora_enabled = False
        self.lora_path = None

    def generate(self, request: Any) -> Image.Image:
        self.ensure_pipeline()
        self.generate_calls.append(request)
        return Image.new("RGB", (request.width, request.height), color=(1, 2, 3))

    def release(self) -> dict[str, int | str]:
        self.release_calls += 1
        self.pipeline_loaded = False
        self.lora_loaded = False
        return {"memory_allocated_after_release": 0}


def _paths(tmp_path: Path, *, name: str = "base") -> DiffusersPaths:
    ckpt = tmp_path / f"{name}.safetensors"
    ckpt.write_bytes(b"ckpt")
    cfg = tmp_path / f"{name}_cfg"
    cfg.mkdir(exist_ok=True)
    (cfg / "model_index.json").write_text("{}", encoding="utf-8")
    return DiffusersPaths(checkpoint=ckpt, config_dir=cfg)


def _write_character(root: Path) -> Path:
    chars = root / "characters"
    pkg = chars / "demo"
    pkg.mkdir(parents=True)
    (pkg / "demo.safetensors").write_bytes(b"lora")
    (pkg / "character.json").write_text(
        """
{
  "schema_version": 1,
  "id": "demo",
  "display_name": "Demo",
  "model": {
    "base_model": "cagliostrolab/animagine-xl-4.0",
    "lora_path": "demo.safetensors",
    "trigger_token": "trg",
    "default_weight": 1.0
  },
  "prompt": {
    "template": "{trigger}, {base_prompt}, {user_prompt}",
    "base_prompt": "a creature",
    "negative_prompt": "bad"
  },
  "capabilities": {"text_to_image": true},
  "backends": {
    "local_comfyui": {
      "workflow": "workflows/sdxl_lora.json",
      "checkpoint_id": "c",
      "lora_asset_id": "l"
    }
  }
}
""".strip(),
        encoding="utf-8",
    )
    return chars


def _service(tmp_path: Path, **kwargs: Any) -> GenerationService:
    chars = _write_character(tmp_path)
    registry = CharacterRegistry()
    registry.load(chars)
    return GenerationService(registry, **kwargs)


def test_ui_module_exports_weight_helper_only() -> None:
    assert hasattr(ui_le, "validate_ui_lora_weight_for_engine")
    for name in (
        "UI_LABEL_COMFY",
        "UI_LABEL_DIFFUSERS",
        "LOCAL_ENGINE_UI_CHOICES",
        "apply_local_engine_choice",
        "local_engine_to_ui_label",
        "ui_label_to_local_engine",
        "format_local_engine_switch_error",
    ):
        assert not hasattr(ui_le, name), f"unexpected Comfy-era export: {name}"


def test_validate_diffusers_weight_bounds() -> None:
    validate_ui_lora_weight_for_engine(LocalEngine.DIFFUSERS, 0.0)
    validate_ui_lora_weight_for_engine(LocalEngine.DIFFUSERS, 0.7)
    validate_ui_lora_weight_for_engine(LocalEngine.DIFFUSERS, 1.0)
    with pytest.raises(ValueError, match="0.0"):
        validate_ui_lora_weight_for_engine(LocalEngine.DIFFUSERS, 1.05)
    with pytest.raises(ValueError, match="Diffusers"):
        validate_ui_lora_weight_for_engine(LocalEngine.DIFFUSERS, 1.5)
    # Deprecated comfy label migrates; still Diffusers bounds.
    with pytest.raises(ValueError, match="Diffusers"):
        validate_ui_lora_weight_for_engine("comfy", 1.5)


def test_weight_over_one_skips_generate(tmp_path: Path) -> None:
    service = _service(tmp_path)
    sess = RecordingSession()
    service.set_diffusers_paths(_paths(tmp_path), diffusers_session=sess)
    generate_calls: list[Any] = []
    original = service.generate

    def spy(req: GenerateRequest) -> Any:
        generate_calls.append(req)
        return original(req)

    service.generate = spy  # type: ignore[method-assign]

    with pytest.raises(ValueError):
        validate_ui_lora_weight_for_engine(service.local_engine, 1.2)
    assert generate_calls == []

    validate_ui_lora_weight_for_engine(service.local_engine, 0.7)
    service.generate(
        GenerateRequest(
            character_id="demo",
            user_input="x",
            seed=1,
            width=16,
            height=16,
            lora_weight=0.7,
            mode=RuntimeMode.LOCAL,
        )
    )
    validate_ui_lora_weight_for_engine(service.local_engine, 1.0)
    service.generate(
        GenerateRequest(
            character_id="demo",
            user_input="y",
            seed=2,
            width=16,
            height=16,
            lora_weight=1.0,
            mode=RuntimeMode.LOCAL,
        )
    )
    assert len(generate_calls) == 2
    assert sess.generate_calls[0].lora_weight == 0.7
    assert sess.generate_calls[1].lora_weight == 1.0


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
            for key in ("label", "value", "info"):
                val = props.get(key)
                if isinstance(val, str) and val.strip():
                    labels.append(val)
            choices = props.get("choices")
            if isinstance(choices, list):
                for item in choices:
                    if isinstance(item, str):
                        labels.append(item)
                    elif isinstance(item, (list, tuple)) and item:
                        labels.append(str(item[0]))
    return labels


def test_build_app_default_diffusers_and_no_comfy_ui(tmp_path: Path) -> None:
    chars = _write_character(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    demo = build_app(
        characters_root=chars,
        data_root=data,
        history_root=tmp_path / "history",
        resource_root=REPO_ROOT,
        mock_force=True,
        demo_only=True,
        diffusers_paths=None,
    )
    release = getattr(demo, "_dorofill_release_local", None)
    assert callable(release)
    # Unconfigured Diffusers may still expose a release hook; must be idempotent.
    release()
    release()
    assert demo._dorofill_release_local is release

    labels = "\n".join(_collect_labels(demo))
    for banned in ("ComfyUI", "Comfy", "comfyui", "本地引擎", "引擎切换"):
        assert banned not in labels, f"unexpected UI text: {banned}"

    closed = {"n": 0}

    def fake_close() -> None:
        closed["n"] += 1

    demo.close = fake_close  # type: ignore[method-assign]
    _close_demo(demo)
    assert closed["n"] == 1


def test_build_app_with_injected_diffusers_paths(tmp_path: Path) -> None:
    chars = _write_character(tmp_path)
    paths = _paths(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    demo = build_app(
        characters_root=chars,
        data_root=data,
        history_root=tmp_path / "history",
        resource_root=REPO_ROOT,
        mock_force=True,
        demo_only=True,
        diffusers_paths=paths,
    )
    service = _service(tmp_path / "svc", diffusers_paths=paths)
    assert service.local_engine is LocalEngine.DIFFUSERS
    assert service.local_backend.backend_id == "local_diffusers"
    demo._dorofill_release_local()
    demo._dorofill_release_local()
