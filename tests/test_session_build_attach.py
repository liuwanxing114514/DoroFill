"""Session build/attach/detach/dispose/warmup isolation (no GPU)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from dorofill.inference.diffusers_lora import (
    DiffusersGenerateRequest,
    DiffusersLoraSession,
    DiffusersPaths,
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
            is_available=lambda: False,
        )

    def device(self, name: str) -> str:
        return name

    def Generator(self, *, device: object) -> _FakeGenerator:
        return _FakeGenerator(device)


class _FakePipe:
    def __init__(self, *, name: str = "p") -> None:
        self.name = name
        self.vae_scale_factor = 8
        self.unet = SimpleNamespace(config=SimpleNamespace(sample_size=128))
        self.load_calls: list[tuple[str, str, str]] = []
        self.set_adapter_calls: list[tuple[list[str], list[float]]] = []
        self.infer_calls: list[dict] = []
        self.disposed = False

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

    def unload_lora_weights(self) -> None:
        pass

    def __call__(self, **kwargs: object) -> SimpleNamespace:
        self.infer_calls.append(dict(kwargs))
        if kwargs.get("output_type") == "latent":
            return SimpleNamespace(images=[], latents=object())
        return SimpleNamespace(images=[Image.new("RGB", (8, 8), color=(1, 2, 3))])


def _paths(tmp_path: Path) -> DiffusersPaths:
    ckpt = tmp_path / "model.safetensors"
    ckpt.write_bytes(b"x")
    cfg = tmp_path / "config"
    cfg.mkdir()
    (cfg / "model_index.json").write_text("{}", encoding="utf-8")
    return DiffusersPaths(checkpoint=ckpt, config_dir=cfg)


def _session(tmp_path: Path, pipes: list[_FakePipe] | None = None) -> DiffusersLoraSession:
    built: list[_FakePipe] = pipes if pipes is not None else []

    def loader(*_a: object, **_k: object) -> _FakePipe:
        pipe = _FakePipe(name=f"p{len(built)}")
        built.append(pipe)
        return pipe

    return DiffusersLoraSession(
        _paths(tmp_path),
        pipeline_loader=loader,
        torch_module=_FakeTorch(),
    )


def test_build_pipeline_does_not_write_shared_pipe(tmp_path: Path) -> None:
    session = _session(tmp_path)
    candidate = session.build_pipeline()
    assert candidate is not None
    assert session.get_attached_pipeline() is None
    assert session.pipeline_loaded is False
    assert session.pipeline_load_count == 1


def test_attach_swaps_and_returns_old(tmp_path: Path) -> None:
    session = _session(tmp_path)
    a = session.build_pipeline()
    old = session.attach_pipeline(a, identity="id-a", generation=1)
    assert old is None
    assert session.get_attached_pipeline() is a
    assert session.attached_generation == 1
    b = session.build_pipeline()
    replaced = session.attach_pipeline(b, identity="id-b", generation=2)
    assert replaced is a
    assert session.get_attached_pipeline() is b
    session.dispose_pipeline(replaced)
    assert session.get_attached_pipeline() is b


def test_dispose_does_not_clear_attached(tmp_path: Path) -> None:
    session = _session(tmp_path)
    a = session.build_pipeline()
    b = session.build_pipeline()
    session.attach_pipeline(a, identity="a", generation=1)
    session.dispose_pipeline(b)
    assert session.get_attached_pipeline() is a
    assert session.pipeline_loaded is True


def test_attach_resets_lora_fields(tmp_path: Path) -> None:
    session = _session(tmp_path)
    pipe = session.build_pipeline()
    session.attach_pipeline(pipe, identity="g1", generation=1)
    lora = tmp_path / "a.safetensors"
    lora.write_bytes(b"l")
    session.load_lora(lora)
    assert session.lora_loaded
    assert session.lora_bound_generation == 1
    pipe2 = session.build_pipeline()
    session.attach_pipeline(pipe2, identity="g2", generation=2)
    assert session.lora_loaded is False
    assert session.lora_path is None
    assert session.lora_bound_generation is None


def test_same_lora_path_reloads_after_new_generation(tmp_path: Path) -> None:
    session = _session(tmp_path)
    p1 = session.build_pipeline()
    session.attach_pipeline(p1, identity="g1", generation=1)
    lora = tmp_path / "a.safetensors"
    lora.write_bytes(b"l")
    session.load_lora(lora)
    assert len(p1.load_calls) == 1
    p2 = session.build_pipeline()
    session.attach_pipeline(p2, identity="g2", generation=2)
    session.load_lora(lora)
    assert len(p2.load_calls) == 1


def test_warmup_does_not_increment_formal_count(tmp_path: Path) -> None:
    session = _session(tmp_path)
    candidate = session.build_pipeline()
    result = session.warmup_pipeline(candidate)
    assert result.attempted is True
    assert result.succeeded is True
    assert session.formal_inference_count == 0
    assert session.get_attached_pipeline() is None
    session.attach_pipeline(candidate, identity="w", generation=1)
    session.generate_with_attached_pipeline(
        DiffusersGenerateRequest(
            prompt="p",
            negative_prompt="n",
            seed=1,
            width=64,
            height=64,
            steps=1,
            guidance_scale=1.0,
        )
    )
    assert session.formal_inference_count == 1


def test_warmup_failure_still_allows_attach(tmp_path: Path) -> None:
    class _BoomPipe(_FakePipe):
        def __call__(self, **kwargs: object) -> SimpleNamespace:
            raise RuntimeError("boom-warmup")

    def loader(*_a: object, **_k: object) -> _BoomPipe:
        return _BoomPipe()

    session = DiffusersLoraSession(
        _paths(tmp_path),
        pipeline_loader=loader,
        torch_module=_FakeTorch(),
    )
    candidate = session.build_pipeline()
    warm = session.warmup_pipeline(candidate)
    assert warm.attempted and not warm.succeeded
    session.attach_pipeline(candidate, identity="x", generation=3)
    assert session.get_attached_pipeline() is candidate


def test_detach_returns_pipe_and_clears(tmp_path: Path) -> None:
    session = _session(tmp_path)
    pipe = session.build_pipeline()
    session.attach_pipeline(pipe, identity="d", generation=1)
    detached = session.detach_pipeline()
    assert detached is pipe
    assert session.get_attached_pipeline() is None
    assert session.attached_identity is None
