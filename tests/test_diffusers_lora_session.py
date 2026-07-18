"""Unit tests for DiffusersLoraSession (no GPU required).

Optional A1 GPU smoke is marked ``a1_gpu`` and skipped unless
``DOROFILL_RUN_A1_GPU=1`` is set.
"""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from dorofill.inference.diffusers_lora import (
    DEFAULT_LORA_WEIGHT,
    DiffusersGenerateRequest,
    DiffusersLoraSession,
    DiffusersPaths,
    resolve_lora_weight,
)


class _FakeGenerator:
    def __init__(self, device: object) -> None:
        self.device = device
        self.seed: int | None = None

    def manual_seed(self, seed: int) -> _FakeGenerator:
        self.seed = int(seed)
        return self


class _FakeTorch:
    def __init__(self) -> None:
        self.bfloat16 = "bf16"
        self.cuda = SimpleNamespace(
            memory_allocated=lambda: 0,
            memory_reserved=lambda: 0,
            empty_cache=lambda: None,
            synchronize=lambda: None,
        )
        self.generators: list[_FakeGenerator] = []

    def device(self, name: str) -> str:
        return name

    def Generator(self, *, device: object) -> _FakeGenerator:
        gen = _FakeGenerator(device)
        self.generators.append(gen)
        return gen


class _FakePipe:
    def __init__(self) -> None:
        self.load_calls: list[tuple[str, str, str]] = []
        self.set_adapter_calls: list[tuple[list[str], list[float]]] = []
        self.disable_calls = 0
        self.unload_calls = 0
        self.infer_calls: list[dict] = []
        self.generators_seen: list[object] = []

    def load_lora_weights(
        self,
        lora_dir: str,
        *,
        weight_name: str,
        adapter_name: str,
        local_files_only: bool = True,
    ) -> None:
        self.load_calls.append((lora_dir, weight_name, adapter_name))

    def set_adapters(self, names: list[str], adapter_weights: list[float]) -> None:
        self.set_adapter_calls.append((list(names), [float(w) for w in adapter_weights]))

    def disable_lora(self) -> None:
        self.disable_calls += 1

    def unload_lora_weights(self) -> None:
        self.unload_calls += 1

    def __call__(self, **kwargs: object) -> SimpleNamespace:
        self.infer_calls.append(dict(kwargs))
        self.generators_seen.append(kwargs.get("generator"))
        return SimpleNamespace(images=[Image.new("RGB", (8, 8), color=(120, 80, 40))])


def _touch_ckpt_and_config(root: Path) -> DiffusersPaths:
    ckpt = root / "model.safetensors"
    ckpt.write_bytes(b"fake")
    cfg = root / "config"
    cfg.mkdir()
    (cfg / "model_index.json").write_text("{}", encoding="utf-8")
    return DiffusersPaths(checkpoint=ckpt, config_dir=cfg)


def _make_session(tmp_path: Path) -> tuple[DiffusersLoraSession, _FakePipe, _FakeTorch]:
    paths = _touch_ckpt_and_config(tmp_path)
    fake_pipe = _FakePipe()
    fake_torch = _FakeTorch()
    loads: list[int] = []

    def loader(torch: object, checkpoint: Path, config_dir: Path, dtype: object, device: object) -> _FakePipe:
        loads.append(1)
        assert torch is fake_torch
        assert dtype == "bf16"
        assert device == "cuda:0"
        return fake_pipe

    session = DiffusersLoraSession(
        paths,
        pipeline_loader=loader,
        torch_module=fake_torch,
    )
    # stash for assertions about load count via session.pipeline_load_count
    return session, fake_pipe, fake_torch


def _req(**overrides: object) -> DiffusersGenerateRequest:
    base = dict(
        prompt="p",
        negative_prompt="n",
        seed=42,
        width=64,
        height=64,
        steps=2,
        guidance_scale=5.0,
        lora_weight=None,
    )
    base.update(overrides)
    return DiffusersGenerateRequest(**base)  # type: ignore[arg-type]


def test_resolve_lora_weight_none_is_default() -> None:
    assert resolve_lora_weight(None) == DEFAULT_LORA_WEIGHT == 1.0


@pytest.mark.parametrize("w", [0.0, 0.7, 1.0])
def test_resolve_lora_weight_legal(w: float) -> None:
    assert resolve_lora_weight(w) == w


@pytest.mark.parametrize("w", [-0.01, 1.01, 2.0])
def test_resolve_lora_weight_rejects_oob(w: float) -> None:
    with pytest.raises(ValueError, match="lora_weight"):
        resolve_lora_weight(w)


def test_rejects_non_bf16_dtype(tmp_path: Path) -> None:
    paths = _touch_ckpt_and_config(tmp_path)
    with pytest.raises(ValueError, match="bfloat16"):
        DiffusersLoraSession(paths, dtype="float16")


def test_pipeline_loaded_only_once(tmp_path: Path) -> None:
    session, pipe, _torch = _make_session(tmp_path)
    session.ensure_pipeline()
    session.ensure_pipeline()
    session.generate(_req(seed=1))
    session.generate(_req(seed=2))
    assert session.pipeline_load_count == 1
    assert session.pipeline_loaded
    assert len(pipe.infer_calls) == 2


def test_missing_checkpoint_raises(tmp_path: Path) -> None:
    paths = DiffusersPaths(
        checkpoint=tmp_path / "missing.safetensors",
        config_dir=tmp_path / "cfg",
    )
    (paths.config_dir).mkdir()
    (paths.config_dir / "model_index.json").write_text("{}", encoding="utf-8")
    session = DiffusersLoraSession(
        paths,
        pipeline_loader=lambda *a, **k: _FakePipe(),
        torch_module=_FakeTorch(),
    )
    with pytest.raises(FileNotFoundError):
        session.ensure_pipeline()


def test_same_lora_reload_is_noop(tmp_path: Path) -> None:
    session, pipe, _ = _make_session(tmp_path)
    lora = tmp_path / "a.safetensors"
    lora.write_bytes(b"lora")
    session.load_lora(lora)
    session.load_lora(lora)
    assert len(pipe.load_calls) == 1
    assert session.lora_loaded is True
    assert session.lora_enabled is True


def test_switch_lora_requires_unload(tmp_path: Path) -> None:
    session, pipe, _ = _make_session(tmp_path)
    a = tmp_path / "a.safetensors"
    b = tmp_path / "b.safetensors"
    a.write_bytes(b"a")
    b.write_bytes(b"b")
    session.load_lora(a)
    with pytest.raises(RuntimeError, match="unload_lora"):
        session.load_lora(b)
    assert len(pipe.load_calls) == 1
    session.unload_lora()
    session.load_lora(b)
    assert len(pipe.load_calls) == 2
    assert pipe.unload_calls == 1
    assert session.lora_path == b.resolve()


def test_missing_lora_file(tmp_path: Path) -> None:
    session, _, _ = _make_session(tmp_path)
    with pytest.raises(FileNotFoundError):
        session.load_lora(tmp_path / "nope.safetensors")


def test_set_weight_without_lora_raises(tmp_path: Path) -> None:
    session, _, _ = _make_session(tmp_path)
    with pytest.raises(RuntimeError, match="load_lora"):
        session.set_lora_weight(1.0)


def test_set_weight_oob_raises(tmp_path: Path) -> None:
    session, _, _ = _make_session(tmp_path)
    lora = tmp_path / "a.safetensors"
    lora.write_bytes(b"x")
    session.load_lora(lora)
    with pytest.raises(ValueError):
        session.set_lora_weight(1.5)


def test_disable_enable_state(tmp_path: Path) -> None:
    session, pipe, _ = _make_session(tmp_path)
    lora = tmp_path / "a.safetensors"
    lora.write_bytes(b"x")
    session.load_lora(lora)
    assert session.lora_loaded and session.lora_enabled
    session.disable_lora()
    assert session.lora_loaded is True
    assert session.lora_enabled is False
    assert pipe.disable_calls == 1
    session.set_lora_weight(0.7)
    assert session.lora_enabled is True
    assert session.current_lora_weight == 0.7
    assert pipe.set_adapter_calls[-1] == (["doro"], [0.7])


def test_unload_restores_state_and_is_safe_when_empty(tmp_path: Path) -> None:
    session, pipe, _ = _make_session(tmp_path)
    session.unload_lora()  # no-op
    assert pipe.unload_calls == 0
    lora = tmp_path / "a.safetensors"
    lora.write_bytes(b"x")
    session.load_lora(lora)
    session.unload_lora()
    assert session.lora_loaded is False
    assert session.lora_enabled is False
    assert session.lora_path is None
    assert pipe.unload_calls == 1
    session.unload_lora()  # still safe
    assert pipe.unload_calls == 1


def test_generate_none_weight_maps_to_1(tmp_path: Path) -> None:
    session, pipe, _ = _make_session(tmp_path)
    lora = tmp_path / "a.safetensors"
    lora.write_bytes(b"x")
    session.load_lora(lora)
    pipe.set_adapter_calls.clear()
    session.generate(_req(lora_weight=None))
    assert pipe.set_adapter_calls[-1] == (["doro"], [1.0])


def test_generate_uses_fresh_generator_and_seed(tmp_path: Path) -> None:
    session, pipe, torch = _make_session(tmp_path)
    session.generate(_req(seed=42))
    session.generate(_req(seed=99))
    assert len(torch.generators) == 2
    assert torch.generators[0] is not torch.generators[1]
    assert torch.generators[0].seed == 42
    assert torch.generators[1].seed == 99
    assert pipe.generators_seen[0] is torch.generators[0]
    assert pipe.generators_seen[1] is torch.generators[1]


def test_disable_not_silently_reenabled_by_generate(tmp_path: Path) -> None:
    session, pipe, _ = _make_session(tmp_path)
    lora = tmp_path / "a.safetensors"
    lora.write_bytes(b"x")
    session.load_lora(lora)
    session.disable_lora()
    before = pipe.disable_calls
    session.generate(_req(lora_weight=1.0))
    assert session.lora_enabled is False
    assert pipe.disable_calls >= before


def test_release_idempotent_and_reload(tmp_path: Path) -> None:
    session, pipe, _ = _make_session(tmp_path)
    lora = tmp_path / "a.safetensors"
    lora.write_bytes(b"x")
    session.load_lora(lora)
    session.generate(_req())
    mem1 = session.release()
    assert session.pipeline_loaded is False
    assert session.lora_loaded is False
    mem2 = session.release()  # idempotent
    assert "memory_allocated_after_release" in mem1
    assert "memory_allocated_after_release" in mem2

    # After release, lazy-load again (new pipe instance from loader).
    session.generate(_req(seed=7))
    assert session.pipeline_load_count == 2
    assert session.pipeline_loaded is True


# ---------------------------------------------------------------------------
# Optional A1 GPU smoke (not run in default suite unless env set)
# ---------------------------------------------------------------------------

@pytest.mark.a1_gpu
@pytest.mark.skipif(
    os.environ.get("DOROFILL_RUN_A1_GPU") != "1",
    reason="Set DOROFILL_RUN_A1_GPU=1 to run A1 ROCm Diffusers smoke",
)
def test_a1_gpu_single_image_smoke(tmp_path: Path) -> None:
    checkpoint = Path(
        r"D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors"
        r"\animagine-xl-4.0.safetensors"
    )
    config_dir = Path(
        r"D:\app\models\diffusers-configs\stable-diffusion-xl-base-1.0@46216598"
    )
    lora = Path(
        r"E:\dorotool\data\doro\train\m4_v1_training_runs"
        r"\v1_20260716_r1_frozen_retry2\animagine_xl4_rank16_1500"
        r"\doro_m4_v1_rank16_step1500.safetensors"
    )
    if not checkpoint.is_file() or not (config_dir / "model_index.json").is_file():
        pytest.skip("M2.2 checkpoint/config not present")
    if not lora.is_file():
        pytest.skip("M2.2 LoRA not present")

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("DIFFUSERS_OFFLINE", "1")

    session = DiffusersLoraSession(DiffusersPaths(checkpoint=checkpoint, config_dir=config_dir))
    try:
        session.load_lora(lora)
        session.set_lora_weight(1.0)
        image = session.generate(
            DiffusersGenerateRequest(
                prompt=(
                    "drx_doro, a small white quadrupedal chibi creature with fluffy pink hair, "
                    "looking at viewer, simple background, masterpiece, best quality"
                ),
                negative_prompt="lowres, bad anatomy, worst quality",
                seed=42,
                width=768,
                height=768,
                steps=8,
                guidance_scale=5.0,
                lora_weight=1.0,
            )
        )
        out = tmp_path / "a1_smoke.png"
        image.save(out)
        assert out.stat().st_size > 1000
    finally:
        session.release()
