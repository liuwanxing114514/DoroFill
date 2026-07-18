"""LocalEngine wiring: Diffusers-only (M2.6), no Comfy fallback."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from dorofill.backends.base import (
    TASK_TEXT_TO_IMAGE,
    BackendGenerateRequest,
    BackendSupport,
)
from dorofill.backends.local_diffusers import LocalDiffusersBackend
from dorofill.generation import GenerateRequest, GenerationService
from dorofill.inference.diffusers_lora import DiffusersPaths
from dorofill.models import CharacterPackage
from dorofill.registry import CharacterRegistry
from dorofill.runtime.local_engine import LocalEngine
from dorofill.runtime.modes import RuntimeMode
from dorofill.runtime.router import BackendRouter

REPO_ROOT = Path(__file__).resolve().parents[1]


class RecordingSession:
    def __init__(self) -> None:
        self.pipeline_load_count = 0
        self.pipeline_loaded = False
        self.lora_loaded = False
        self.lora_enabled = False
        self.lora_path: Path | None = None
        self.load_calls: list[Path] = []
        self.unload_calls = 0
        self.generate_calls: list[Any] = []
        self.release_calls = 0
        self.fail_generate_with: BaseException | None = None

    def ensure_pipeline(self) -> None:
        if not self.pipeline_loaded:
            self.pipeline_load_count += 1
            self.pipeline_loaded = True

    def load_lora(self, lora_path: Path | str, *, adapter_name: str | None = None) -> None:
        path = Path(lora_path).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"lora not found: {path}")
        if self.lora_loaded and self.lora_path is not None:
            if self.lora_path.resolve() == path:
                return
            raise RuntimeError("unload first")
        self.ensure_pipeline()
        self.load_calls.append(path)
        self.lora_path = path
        self.lora_loaded = True
        self.lora_enabled = True

    def unload_lora(self) -> None:
        if not self.lora_loaded:
            return
        self.unload_calls += 1
        self.lora_path = None
        self.lora_loaded = False
        self.lora_enabled = False

    def generate(self, request: Any) -> Image.Image:
        self.ensure_pipeline()
        if self.fail_generate_with is not None:
            raise self.fail_generate_with
        self.generate_calls.append(request)
        return Image.new("RGB", (request.width, request.height), color=(10, 20, 30))

    def release(self) -> dict[str, int | str]:
        self.release_calls += 1
        self.pipeline_loaded = False
        self.lora_loaded = False
        self.lora_enabled = False
        self.lora_path = None
        return {
            "memory_allocated_before_release": 100,
            "memory_reserved_before_release": 100,
            "memory_allocated_after_release": 1,
            "memory_reserved_after_release": 1,
        }


@dataclass
class FakeBackend:
    backend_id: str
    healthy: bool = True
    support: bool = True
    generate_calls: int = 0

    def is_healthy(self) -> bool:
        return self.healthy

    def supports(self, character: CharacterPackage, task: str) -> BackendSupport:
        return BackendSupport(
            self.support and task == TASK_TEXT_TO_IMAGE,
            self.backend_id,
            reasons=() if self.support else ("not supported",),
            setup_steps=("configure me",) if not self.support else (),
        )

    def generate(self, request: BackendGenerateRequest) -> Image.Image:
        self.generate_calls += 1
        return Image.new("RGB", (8, 8), color=(1, 2, 3))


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
      "checkpoint_id": "animagine-xl-4",
      "lora_asset_id": "doro-lora-v1"
    },
    "cloud": {
      "provider": "huggingface",
      "model": "demo/model",
      "lora_reference": "demo/lora"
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


def test_default_engine_is_diffusers_without_paths(tmp_path: Path) -> None:
    service = _service(tmp_path)
    assert service.local_engine is LocalEngine.DIFFUSERS
    assert service.local_backend.backend_id == "local_diffusers"
    assert isinstance(service.local_backend, LocalDiffusersBackend)
    assert service.diffusers_paths is None
    assert service.router.local is service.local_backend
    assert service.local_backend.is_healthy() is False


def test_construct_with_deprecated_comfy_engine_migrates(tmp_path: Path) -> None:
    service = _service(tmp_path, local_engine="comfy")
    assert service.local_engine is LocalEngine.DIFFUSERS
    assert service.local_backend.backend_id == "local_diffusers"


def test_set_local_engine_comfy_migrates_to_diffusers(tmp_path: Path) -> None:
    service = _service(tmp_path)
    sess = RecordingSession()
    paths = _paths(tmp_path)
    service.set_local_engine(
        LocalEngine.DIFFUSERS, paths=paths, diffusers_session=sess
    )
    service.set_local_engine("comfy")
    assert service.local_engine is LocalEngine.DIFFUSERS
    assert service.local_backend.backend_id == "local_diffusers"
    # Migrating label alone does not tear down the current Diffusers session.
    assert sess.release_calls == 0


def test_inject_diffusers_paths_and_session(tmp_path: Path) -> None:
    service = _service(tmp_path)
    sess = RecordingSession()
    paths = _paths(tmp_path)
    service.set_diffusers_paths(paths, diffusers_session=sess)
    assert service.local_engine is LocalEngine.DIFFUSERS
    assert service.local_backend.backend_id == "local_diffusers"
    assert isinstance(service.local_backend, LocalDiffusersBackend)
    assert service.router.local is service.local_backend
    assert sess.release_calls == 0
    assert service.local_backend.is_healthy() is True


def test_same_paths_is_noop(tmp_path: Path) -> None:
    service = _service(tmp_path)
    sess = RecordingSession()
    paths = _paths(tmp_path)
    service.set_diffusers_paths(paths, diffusers_session=sess)
    backend_before = service.local_backend
    router_before = service.router

    service.set_diffusers_paths(paths)
    assert service.local_backend is backend_before
    assert service.router is router_before
    assert sess.release_calls == 0


def test_paths_change_releases_old_session_once(tmp_path: Path) -> None:
    service = _service(tmp_path)
    sess_a = RecordingSession()
    sess_b = RecordingSession()
    paths_a = _paths(tmp_path, name="a")
    paths_b = _paths(tmp_path, name="b")

    service.set_diffusers_paths(paths_a, diffusers_session=sess_a)
    service.set_diffusers_paths(paths_b, diffusers_session=sess_b)
    assert sess_a.release_calls == 1
    assert sess_b.release_calls == 0
    assert service.local_backend.session is sess_b
    assert Path(service.diffusers_paths.checkpoint).name == "b.safetensors"


def test_failed_paths_switch_keeps_old_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path)
    sess = RecordingSession()
    paths = _paths(tmp_path)
    service.set_diffusers_paths(paths, diffusers_session=sess)
    old_backend = service.local_backend
    old_router = service.router
    old_engine = service.local_engine

    def boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("construct failed")

    monkeypatch.setattr("dorofill.generation.LocalDiffusersBackend", boom)
    new_paths = _paths(tmp_path, name="new")
    with pytest.raises(RuntimeError, match="construct failed"):
        service.set_diffusers_paths(
            new_paths, diffusers_session=RecordingSession()
        )

    assert service.local_backend is old_backend
    assert service.router is old_router
    assert service.local_engine is old_engine
    assert sess.release_calls == 0


def test_invalid_paths_keeps_previous_backend(tmp_path: Path) -> None:
    service = _service(tmp_path)
    sess = RecordingSession()
    good = _paths(tmp_path)
    service.set_diffusers_paths(good, diffusers_session=sess)
    old_backend = service.local_backend
    old_router = service.router
    missing = DiffusersPaths(
        checkpoint=tmp_path / "missing.safetensors",
        config_dir=tmp_path / "missing_cfg",
    )
    with pytest.raises(FileNotFoundError):
        service.set_diffusers_paths(missing)
    assert service.local_engine is LocalEngine.DIFFUSERS
    assert service.local_backend is old_backend
    assert service.router is old_router
    assert sess.release_calls == 0


def test_release_local_idempotent_and_keeps_engine(tmp_path: Path) -> None:
    service = _service(tmp_path)
    sess = RecordingSession()
    service.set_diffusers_paths(_paths(tmp_path), diffusers_session=sess)
    r1 = service.release_local()
    r2 = service.release_local()
    assert r1 is not None
    assert r2 is not None
    assert sess.release_calls == 2
    assert service.local_engine is LocalEngine.DIFFUSERS
    assert service.local_backend.backend_id == "local_diffusers"


def test_is_healthy_does_not_call_probe_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    service = _service(tmp_path)
    sess = RecordingSession()
    service.set_diffusers_paths(_paths(tmp_path), diffusers_session=sess)
    probes: list[str] = []

    def _boom(self: Any) -> dict[str, object]:
        probes.append("probe")
        raise AssertionError("is_healthy must not call probe_runtime")

    monkeypatch.setattr(LocalDiffusersBackend, "probe_runtime", _boom)
    assert service.local_backend.is_healthy() is True
    assert probes == []


def test_generate_default_weight_and_explicit(tmp_path: Path) -> None:
    service = _service(tmp_path)
    sess = RecordingSession()
    service.set_diffusers_paths(_paths(tmp_path), diffusers_session=sess)
    service.set_mode(RuntimeMode.LOCAL)

    r1 = service.generate(
        GenerateRequest(
            character_id="demo",
            user_input="hello",
            seed=7,
            width=32,
            height=32,
            steps=2,
            guidance_scale=4.0,
            lora_weight=None,
            mode=RuntimeMode.LOCAL,
        )
    )
    assert r1.ok
    assert r1.backend == "local_diffusers"
    assert sess.generate_calls[0].lora_weight == 1.0

    r2 = service.generate(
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
    assert r2.ok
    assert sess.generate_calls[1].lora_weight == 0.7


def test_local_mode_no_silent_fallback_to_cloud(tmp_path: Path) -> None:
    service = _service(tmp_path)
    sess = RecordingSession()
    service.set_diffusers_paths(_paths(tmp_path), diffusers_session=sess)
    service.local_backend.is_healthy = lambda: False  # type: ignore[method-assign]
    cloud = FakeBackend("cloud_huggingface", healthy=True, support=True)
    service.cloud_backend = cloud  # type: ignore[assignment]
    service.router = BackendRouter(service.local_backend, cloud)

    decision = service.route("demo", mode=RuntimeMode.LOCAL)
    assert decision.needs_setup
    assert decision.backend is None
    assert any("Diffusers" in s or "diffusers" in s.lower() or "LoRA" in s for s in decision.setup_steps)
    assert not any("Comfy" in s for s in decision.setup_steps)


def test_auto_diffusers_falls_back_to_cloud(tmp_path: Path) -> None:
    service = _service(tmp_path)
    sess = RecordingSession()
    service.set_diffusers_paths(_paths(tmp_path), diffusers_session=sess)
    service.local_backend.is_healthy = lambda: False  # type: ignore[method-assign]
    cloud = FakeBackend("cloud_huggingface", healthy=True, support=True)
    service.cloud_backend = cloud  # type: ignore[assignment]
    service.router = BackendRouter(service.local_backend, cloud)

    decision = service.route("demo", mode=RuntimeMode.AUTO)
    assert decision.backend is cloud
    assert decision.backend.backend_id == "cloud_huggingface"
    assert service.local_backend.backend_id == "local_diffusers"
    assert service.router.local.backend_id == "local_diffusers"


def test_local_generate_failure_does_not_call_cloud(tmp_path: Path) -> None:
    service = _service(tmp_path)
    sess = RecordingSession()
    sess.fail_generate_with = RuntimeError("diffusers boom")
    service.set_diffusers_paths(_paths(tmp_path), diffusers_session=sess)
    cloud = FakeBackend("cloud_huggingface", healthy=True, support=True)
    service.cloud_backend = cloud  # type: ignore[assignment]
    service.router = BackendRouter(service.local_backend, cloud)

    result = service.generate(
        GenerateRequest(
            character_id="demo",
            user_input="x",
            seed=1,
            width=16,
            height=16,
            mode=RuntimeMode.LOCAL,
        )
    )
    assert not result.ok
    assert "diffusers boom" in (result.error or "")
    assert cloud.generate_calls == 0
    assert result.backend == "local_diffusers"


def test_router_diffusers_setup_steps_hint() -> None:
    local = FakeBackend("local_diffusers", healthy=False, support=False)
    # Empty support steps → router default Diffusers guidance.
    local.supports = lambda character, task: BackendSupport(  # type: ignore[method-assign]
        False,
        local.backend_id,
        reasons=("not supported",),
        setup_steps=(),
    )
    router = BackendRouter(local, None)
    character = CharacterPackage.from_json_dict(
        {
            "schema_version": 1,
            "id": "route_test",
            "display_name": "Route",
            "model": {
                "base_model": "x",
                "lora_path": "a.safetensors",
                "trigger_token": "t",
            },
            "prompt": {
                "template": "{trigger}, {base_prompt}, {user_prompt}",
                "base_prompt": "b",
            },
            "capabilities": {"text_to_image": True},
            "backends": {
                "local_comfyui": {
                    "workflow": "w.json",
                    "checkpoint_id": "c",
                    "lora_asset_id": "l",
                }
            },
        }
    )
    d = router.select(character, mode=RuntimeMode.LOCAL)
    assert d.needs_setup
    assert any("Diffusers" in s or "checkpoint" in s for s in d.setup_steps)
    assert not any("Comfy" in s for s in d.setup_steps)


def test_local_engine_parse_only_diffusers() -> None:
    assert LocalEngine.parse("diffusers") is LocalEngine.DIFFUSERS
    assert LocalEngine.parse("comfy") is LocalEngine.DIFFUSERS
    assert LocalEngine.parse("comfyui") is LocalEngine.DIFFUSERS
    assert LocalEngine.parse("local_comfyui") is LocalEngine.DIFFUSERS
    with pytest.raises(ValueError, match="unknown local engine"):
        LocalEngine.parse("vulkan")
