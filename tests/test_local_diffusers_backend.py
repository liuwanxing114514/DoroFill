"""No-GPU tests for LocalDiffusersBackend + GenerationService injection."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from dorofill.backends.base import BackendGenerateRequest
from dorofill.backends.local_diffusers import (
    LocalDiffusersBackend,
    resolve_character_lora_file,
    validate_diffusers_lora_weight,
)
from dorofill.generation import GenerateRequest, GenerationService
from dorofill.inference.diffusers_lora import DiffusersPaths
from dorofill.models import CharacterPackage
from dorofill.prompt import BuiltPrompt
from dorofill.registry import CharacterRegistry
from dorofill.runtime.local_engine import LocalEngine
from dorofill.runtime.modes import RuntimeMode


class RecordingSession:
    """Stand-in for DiffusersLoraSession (no torch / no GPU)."""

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


def _paths(tmp_path: Path) -> DiffusersPaths:
    ckpt = tmp_path / "base.safetensors"
    ckpt.write_bytes(b"ckpt")
    cfg = tmp_path / "cfg"
    cfg.mkdir(exist_ok=True)
    (cfg / "model_index.json").write_text("{}", encoding="utf-8")
    return DiffusersPaths(checkpoint=ckpt, config_dir=cfg)


def _character(
    tmp_path: Path,
    *,
    with_lora: bool = True,
    base_model: str = "cagliostrolab/animagine-xl-4.0",
    default_weight: float = 1.0,
    text_to_image: bool = True,
) -> CharacterPackage:
    pkg = tmp_path / "char_pkg"
    pkg.mkdir(exist_ok=True)
    lora_name = "demo.safetensors"
    if with_lora:
        (pkg / lora_name).write_bytes(b"lora")
    data = {
        "schema_version": 1,
        "id": "demo",
        "display_name": "Demo",
        "model": {
            "base_model": base_model,
            "lora_path": lora_name if with_lora else None,
            "lora_repo": None if with_lora else "org/repo",
            "trigger_token": "trg",
            "default_weight": default_weight,
        },
        "prompt": {
            "template": "{trigger}, {base_prompt}, {user_prompt}",
            "base_prompt": "a creature",
            "negative_prompt": "bad",
        },
        "capabilities": {"text_to_image": text_to_image},
        "backends": {
            "local_comfyui": {
                "workflow": "workflows/sdxl_lora.json",
                "checkpoint_id": "animagine-xl-4",
                "lora_asset_id": "doro-lora-v1",
            }
        },
    }
    if not with_lora:
        data["model"]["lora_path"] = None
    return CharacterPackage.from_json_dict(data, package_dir=str(pkg))


def _backend(
    tmp_path: Path,
    session: RecordingSession | None = None,
    **kwargs: Any,
) -> tuple[LocalDiffusersBackend, RecordingSession]:
    sess = session or RecordingSession()
    backend = LocalDiffusersBackend(
        _paths(tmp_path),
        session=sess,  # type: ignore[arg-type]
        require_cuda=False,
        **kwargs,
    )
    return backend, sess


def _breq(
    character: CharacterPackage,
    *,
    lora_weight: float = 1.0,
    seed: int = 42,
) -> BackendGenerateRequest:
    return BackendGenerateRequest(
        character=character,
        prompt=BuiltPrompt(
            positive="pos prompt",
            negative="neg prompt",
            character_id=character.id,
            user_prompt="x",
        ),
        width=64,
        height=96,
        seed=seed,
        steps=4,
        guidance_scale=5.5,
        lora_weight=lora_weight,
    )


def test_backend_id(tmp_path: Path) -> None:
    backend, _ = _backend(tmp_path)
    assert backend.backend_id == "local_diffusers"


def test_is_healthy_static_no_torch_cuda(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []

    class BoomCuda:
        @staticmethod
        def is_available() -> bool:
            calls.append("is_available")
            raise AssertionError("is_healthy must not call torch.cuda.is_available")

        @staticmethod
        def device_count() -> int:
            calls.append("device_count")
            raise AssertionError("is_healthy must not call torch.cuda.device_count")

    fake_torch = SimpleNamespace(cuda=BoomCuda(), version=SimpleNamespace(hip=None), __version__="fake")
    monkeypatch.setitem(__import__("sys").modules, "torch", fake_torch)

    backend, _ = _backend(tmp_path)
    assert backend.is_healthy() is True
    assert calls == []

    # Missing checkpoint → unhealthy, still no cuda
    bad = LocalDiffusersBackend(
        DiffusersPaths(checkpoint=tmp_path / "missing.safetensors", config_dir=_paths(tmp_path).config_dir),
        session=RecordingSession(),  # type: ignore[arg-type]
    )
    assert bad.is_healthy() is False
    assert calls == []


def test_probe_runtime_is_explicit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class Cuda:
        @staticmethod
        def is_available() -> bool:
            return False

        @staticmethod
        def device_count() -> int:
            return 0

    monkeypatch.setitem(
        __import__("sys").modules,
        "torch",
        SimpleNamespace(cuda=Cuda(), version=SimpleNamespace(hip="7.2"), __version__="2.9"),
    )
    backend, _ = _backend(tmp_path)
    info = backend.probe_runtime()
    assert info["cuda_is_available"] is False
    assert info["hip"] == "7.2"


def test_supports_success(tmp_path: Path) -> None:
    backend, _ = _backend(tmp_path)
    char = _character(tmp_path)
    sup = backend.supports(char, "text_to_image")
    assert sup.supported is True


@pytest.mark.parametrize(
    "mutate,fragment",
    [
        ("no_lora_file", "LoRA file not found"),
        ("bad_base", "兼容范围"),
        ("no_tti", "未声明 text_to_image"),
        ("bad_task", "暂不支持"),
    ],
)
def test_supports_failures(tmp_path: Path, mutate: str, fragment: str) -> None:
    backend, _ = _backend(tmp_path)
    if mutate == "no_lora_file":
        char = _character(tmp_path, with_lora=False)
        # force empty local path for local-diffusers rule
        char = CharacterPackage.from_json_dict(
            {
                "schema_version": 1,
                "id": "x",
                "display_name": "X",
                "model": {
                    "base_model": "animagine-xl",
                    "lora_path": "missing.safetensors",
                    "trigger_token": "t",
                },
                "prompt": {"template": "{trigger}, {base_prompt}", "base_prompt": "b"},
                "capabilities": {"text_to_image": True},
                "backends": {
                    "local_comfyui": {
                        "workflow": "w.json",
                        "checkpoint_id": "c",
                        "lora_asset_id": "l",
                    }
                },
            },
            package_dir=str(tmp_path / "empty_pkg"),
        )
        (tmp_path / "empty_pkg").mkdir()
        # no lora file written
    elif mutate == "bad_base":
        char = _character(tmp_path, base_model="runwayml/stable-diffusion-v1-5")
    elif mutate == "no_tti":
        char = _character(tmp_path, text_to_image=False)
    else:
        char = _character(tmp_path)
        sup = backend.supports(char, "image_to_image")
        assert not sup.supported
        assert fragment in sup.summary()
        return

    sup = backend.supports(char, "text_to_image")
    assert not sup.supported
    assert any(fragment in r for r in (sup.reasons or ()))


def test_base_model_compatibility_callable_priority(tmp_path: Path) -> None:
    backend, _ = _backend(
        tmp_path,
        base_model_compatibility=lambda s: s == "custom/ok",
    )
    char = _character(tmp_path, base_model="custom/ok")
    assert backend.supports(char, "text_to_image").supported
    char2 = _character(tmp_path, base_model="cagliostrolab/animagine-xl-4.0")
    assert not backend.supports(char2, "text_to_image").supported


def test_field_mapping_to_session(tmp_path: Path) -> None:
    backend, sess = _backend(tmp_path)
    char = _character(tmp_path)
    img = backend.generate(_breq(char, lora_weight=0.7, seed=99))
    assert img.size == (64, 96)
    assert len(sess.generate_calls) == 1
    req = sess.generate_calls[0]
    assert req.prompt == "pos prompt"
    assert req.negative_prompt == "neg prompt"
    assert req.seed == 99
    assert req.width == 64
    assert req.height == 96
    assert req.steps == 4
    assert req.guidance_scale == 5.5
    assert req.lora_weight == 0.7


def test_weight_gt_one_rejected(tmp_path: Path) -> None:
    backend, sess = _backend(tmp_path)
    char = _character(tmp_path)
    with pytest.raises(ValueError, match="lora_weight"):
        backend.generate(_breq(char, lora_weight=1.5))
    assert sess.generate_calls == []


def test_validate_weight_helper() -> None:
    assert validate_diffusers_lora_weight(0.0) == 0.0
    assert validate_diffusers_lora_weight(1.0) == 1.0
    with pytest.raises(ValueError):
        validate_diffusers_lora_weight(1.01)


def test_session_reuse_and_same_lora_noop(tmp_path: Path) -> None:
    backend, sess = _backend(tmp_path)
    char = _character(tmp_path)
    backend.generate(_breq(char))
    backend.generate(_breq(char))
    assert sess.pipeline_load_count == 1
    assert len(sess.load_calls) == 1
    assert len(sess.generate_calls) == 2


def test_switch_lora_unloads_then_loads(tmp_path: Path) -> None:
    backend, sess = _backend(tmp_path)
    char_a = _character(tmp_path)
    pkg_b = tmp_path / "char_pkg_b"
    pkg_b.mkdir()
    (pkg_b / "other.safetensors").write_bytes(b"other")
    char_b = CharacterPackage.from_json_dict(
        {
            "schema_version": 1,
            "id": "demo_b",
            "display_name": "B",
            "model": {
                "base_model": "animagine",
                "lora_path": "other.safetensors",
                "trigger_token": "t",
                "default_weight": 1.0,
            },
            "prompt": {"template": "{trigger}, {base_prompt}", "base_prompt": "b"},
            "capabilities": {"text_to_image": True},
            "backends": {
                "local_comfyui": {
                    "workflow": "w.json",
                    "checkpoint_id": "c",
                    "lora_asset_id": "l",
                }
            },
        },
        package_dir=str(pkg_b),
    )
    backend.generate(_breq(char_a))
    backend.generate(_breq(char_b))
    assert sess.unload_calls == 1
    assert len(sess.load_calls) == 2
    assert sess.load_calls[1].name == "other.safetensors"


def test_missing_lora_raises_filenotfound(tmp_path: Path) -> None:
    backend, _ = _backend(tmp_path)
    char = CharacterPackage.from_json_dict(
        {
            "schema_version": 1,
            "id": "gone",
            "display_name": "Gone",
            "model": {
                "base_model": "animagine",
                "lora_path": "nope.safetensors",
                "trigger_token": "t",
            },
            "prompt": {"template": "{trigger}, {base_prompt}", "base_prompt": "b"},
            "capabilities": {"text_to_image": True},
            "backends": {
                "local_comfyui": {
                    "workflow": "w.json",
                    "checkpoint_id": "c",
                    "lora_asset_id": "l",
                }
            },
        },
        package_dir=str(tmp_path / "pkg"),
    )
    (tmp_path / "pkg").mkdir()
    with pytest.raises(FileNotFoundError):
        backend.generate(_breq(char))


def test_underlying_exception_not_swallowed(tmp_path: Path) -> None:
    backend, sess = _backend(tmp_path)
    sess.fail_generate_with = RuntimeError("shape mismatch boom")
    char = _character(tmp_path)
    with pytest.raises(RuntimeError, match="shape mismatch boom"):
        backend.generate(_breq(char))


def test_release_idempotent(tmp_path: Path) -> None:
    backend, sess = _backend(tmp_path)
    char = _character(tmp_path)
    backend.generate(_breq(char))
    r1 = backend.release()
    r2 = backend.close()
    assert sess.release_calls == 2
    assert "memory_allocated_after_release" in r1
    assert "memory_allocated_after_release" in r2


def test_resolve_character_lora_file(tmp_path: Path) -> None:
    char = _character(tmp_path)
    path = resolve_character_lora_file(char)
    assert path.is_file()


# --- GenerationService injection (no UI) ---------------------------------


def test_generation_service_inject_default_weight_1_0(tmp_path: Path) -> None:
    # Install a real character package under tmp for registry load
    chars = tmp_path / "characters"
    pkg = chars / "demo"
    pkg.mkdir(parents=True)
    lora = pkg / "demo.safetensors"
    lora.write_bytes(b"lora")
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
    }
  }
}
""".strip(),
        encoding="utf-8",
    )

    registry = CharacterRegistry()
    registry.load(chars)
    sess = RecordingSession()
    service = GenerationService(
        registry,
        mock=False,
        mock_force=False,
        local_engine=LocalEngine.DIFFUSERS,
        diffusers_paths=_paths(tmp_path),
        diffusers_session=sess,
    )
    service.set_mode(RuntimeMode.LOCAL)

    result = service.generate(
        GenerateRequest(
            character_id="demo",
            user_input="hello",
            seed=7,
            width=32,
            height=32,
            steps=2,
            guidance_scale=4.0,
            lora_weight=None,  # → default_weight 1.0
            mode=RuntimeMode.LOCAL,
        )
    )
    assert result.ok
    assert result.backend == "local_diffusers"
    assert result.image is not None
    assert result.image.size == (32, 32)
    assert len(sess.generate_calls) == 1
    assert sess.generate_calls[0].lora_weight == 1.0
    assert sess.generate_calls[0].prompt  # BuiltPrompt positive flowed through
    assert "trg" in result.prompt.positive


def test_generation_service_explicit_weight_override(tmp_path: Path) -> None:
    chars = tmp_path / "characters"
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
    "base_model": "animagine-xl",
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
    registry = CharacterRegistry()
    registry.load(chars)
    sess = RecordingSession()
    service = GenerationService(
        registry,
        local_engine=LocalEngine.DIFFUSERS,
        diffusers_paths=_paths(tmp_path),
        diffusers_session=sess,
    )

    result = service.generate(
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
    assert result.ok
    assert result.backend == "local_diffusers"
    assert sess.generate_calls[0].lora_weight == 0.7
