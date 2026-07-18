"""PipelineRuntime single-flight, token, locks, failure semantics (mock, no GPU)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from dorofill.inference.diffusers_lora import DiffusersLoraSession, DiffusersPaths
from dorofill.inference.pipeline_runtime import (
    PipelineRuntime,
    RuntimeShutdownError,
    RuntimeState,
    make_pipeline_identity,
)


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

    def Generator(self, *, device: object) -> object:
        gen = SimpleNamespace(seed=None)

        def manual_seed(seed: int) -> object:
            gen.seed = int(seed)
            return gen

        gen.manual_seed = manual_seed  # type: ignore[attr-defined]
        return gen


class _FakePipe:
    def __init__(self, *, label: str, fail_warmup: bool = False) -> None:
        self.label = label
        self.fail_warmup = fail_warmup
        self.vae_scale_factor = 8
        self.unet = SimpleNamespace(config=SimpleNamespace(sample_size=128))
        self.load_calls: list[str] = []
        self.infer_calls = 0
        self.set_adapter_calls: list = []

    def load_lora_weights(self, *_a: object, **kwargs: object) -> None:
        self.load_calls.append(str(kwargs.get("weight_name")))

    def set_adapters(self, names: list[str], adapter_weights: list[float]) -> None:
        self.set_adapter_calls.append((names, adapter_weights))

    def unload_lora_weights(self) -> None:
        pass

    def __call__(self, **kwargs: object) -> SimpleNamespace:
        if kwargs.get("output_type") == "latent":
            if self.fail_warmup:
                raise RuntimeError("warmup-boom")
            return SimpleNamespace(images=[], latents=object())
        self.infer_calls += 1
        return SimpleNamespace(images=[Image.new("RGB", (4, 4), color=(9, 9, 9))])


def _make_paths(root: Path, name: str = "model") -> DiffusersPaths:
    root.mkdir(parents=True, exist_ok=True)
    ckpt = root / f"{name}.safetensors"
    ckpt.write_bytes(b"ckpt")
    cfg = root / f"{name}_cfg"
    cfg.mkdir(exist_ok=True)
    (cfg / "model_index.json").write_text("{}", encoding="utf-8")
    return DiffusersPaths(checkpoint=ckpt, config_dir=cfg)


def _runtime(
    tmp_path: Path,
    *,
    pipes: list[_FakePipe] | None = None,
    gate: threading.Event | None = None,
    fail_build_times: int = 0,
) -> tuple[PipelineRuntime, list[_FakePipe], list[int]]:
    built = pipes if pipes is not None else []
    load_count = [0]
    remaining_fails = [fail_build_times]

    def loader(*_a: object, **_k: object) -> _FakePipe:
        if gate is not None:
            gate.wait(timeout=5)
        if remaining_fails[0] > 0:
            remaining_fails[0] -= 1
            raise RuntimeError("build-failed")
        load_count[0] += 1
        pipe = _FakePipe(label=f"p{load_count[0]}")
        built.append(pipe)
        return pipe

    session = DiffusersLoraSession(
        _make_paths(tmp_path, "a"),
        pipeline_loader=loader,
        torch_module=_FakeTorch(),
    )
    rt = PipelineRuntime(session)
    return rt, built, load_count


def test_identities_differ_for_same_basename_different_dirs(tmp_path: Path) -> None:
    d1 = tmp_path / "one"
    d2 = tmp_path / "two"
    d1.mkdir()
    d2.mkdir()
    p1 = _make_paths(d1, "same")
    p2 = _make_paths(d2, "same")
    i1 = make_pipeline_identity(p1, device="cuda:0", dtype="bfloat16")
    i2 = make_pipeline_identity(p2, device="cuda:0", dtype="bfloat16")
    assert p1.checkpoint.name == p2.checkpoint.name
    assert i1.digest != i2.digest


def test_preload_single_flight(tmp_path: Path) -> None:
    gate = threading.Event()
    rt, _built, load_count = _runtime(tmp_path, gate=gate)
    f1 = rt.start_preload()
    f2 = rt.start_preload()
    assert f1 is not None and f1 is f2
    gate.set()
    r1 = f1.result(timeout=5)
    assert r1.attached is True
    assert load_count[0] == 1
    assert rt.start_preload() is None  # already ready


def test_ensure_ready_reuses_attached(tmp_path: Path) -> None:
    rt, _built, load_count = _runtime(tmp_path)
    ready1 = rt.ensure_ready(load_source="generate")
    ready2 = rt.ensure_ready(load_source="generate")
    assert load_count[0] == 1
    assert ready2.pipeline_reused is True
    assert ready1.pipeline_identity == ready2.pipeline_identity


def test_generate_waits_same_future_no_second_load(tmp_path: Path) -> None:
    gate = threading.Event()
    rt, _built, load_count = _runtime(tmp_path, gate=gate)
    f = rt.start_preload()
    assert f is not None
    results: list[object] = []

    def waiter() -> None:
        results.append(rt.ensure_ready())

    t = threading.Thread(target=waiter)
    t.start()
    time.sleep(0.05)
    assert load_count[0] == 0  # still gated
    gate.set()
    t.join(timeout=5)
    f.result(timeout=5)
    assert load_count[0] == 1
    assert len(results) == 1


def test_warmup_failure_still_ready_no_repeat(tmp_path: Path) -> None:
    built: list[_FakePipe] = []

    def loader(*_a: object, **_k: object) -> _FakePipe:
        pipe = _FakePipe(label="w", fail_warmup=True)
        built.append(pipe)
        return pipe

    session = DiffusersLoraSession(
        _make_paths(tmp_path),
        pipeline_loader=loader,
        torch_module=_FakeTorch(),
    )
    rt = PipelineRuntime(session)
    ready = rt.ensure_ready()
    snap = rt.snapshot()
    assert snap.state is RuntimeState.READY
    assert snap.warmup_attempted is True
    assert snap.warmup_succeeded is False
    assert ready.pipeline_identity
    # Second ensure must not rebuild / re-warmup.
    rt.ensure_ready()
    assert len(built) == 1


def test_token_invalid_disposes_only_candidate(tmp_path: Path) -> None:
    gate = threading.Event()
    rt, _, _ = _runtime(tmp_path, gate=gate)
    gate.set()
    rt.ensure_ready()
    attached = rt.session.get_attached_pipeline()
    assert attached is not None
    gate.clear()
    new_paths = _make_paths(tmp_path / "n", "n")
    (tmp_path / "n").mkdir(exist_ok=True)
    rt.set_target_paths(new_paths)
    f = rt.start_preload()
    assert f is not None
    newer = _make_paths(tmp_path / "n2", "n2")
    (tmp_path / "n2").mkdir(exist_ok=True)
    rt.set_target_paths(newer)
    gate.set()
    result = f.result(timeout=5)
    assert result.attached is False
    assert result.discarded_reason is not None
    assert rt.session.get_attached_pipeline() is attached
    rt.shutdown(wait_seconds=0.2)


def test_stale_future_waiter_not_ready(tmp_path: Path) -> None:
    gate = threading.Event()
    rt, _, _ = _runtime(tmp_path, gate=gate)
    f = rt.start_preload()
    assert f is not None
    # Invalidate before completion
    other = _make_paths(tmp_path / "o", "o")
    (tmp_path / "o").mkdir(exist_ok=True)
    rt.set_target_paths(other)
    gate.set()
    result = f.result(timeout=5)
    assert result.attached is False
    snap = rt.snapshot()
    assert snap.target_ready is False


def test_build_failure_keeps_old_pipe_not_ready_for_new(tmp_path: Path) -> None:
    load_n = [0]

    def loader(*_a: object, **_k: object) -> _FakePipe:
        load_n[0] += 1
        if load_n[0] == 1:
            return _FakePipe(label="old")
        raise RuntimeError("new-build-failed")

    session = DiffusersLoraSession(
        _make_paths(tmp_path, "old"),
        pipeline_loader=loader,
        torch_module=_FakeTorch(),
    )
    rt = PipelineRuntime(session)
    rt.ensure_ready()
    old = session.get_attached_pipeline()
    new_paths = _make_paths(tmp_path / "new", "new")
    (tmp_path / "new").mkdir(exist_ok=True)
    rt.set_target_paths(new_paths)
    with pytest.raises(RuntimeError, match="new-build-failed"):
        rt.ensure_ready(load_source="retry")
    assert session.get_attached_pipeline() is old
    snap = rt.snapshot()
    assert snap.state is RuntimeState.FAILED
    assert snap.target_ready is False
    from dorofill.inference.pipeline_runtime import ReadyPipeline

    fake_ready = ReadyPipeline(
        pipeline_generation=rt.pipeline_generation,
        pipeline_identity=snap.target_identity or "",
        pipeline_reused=False,
    )
    with rt.inference_lock:
        assert rt.confirm_ready_for_inference(fake_ready) is False


def test_interleaved_switches_mount_latest_only(tmp_path: Path) -> None:
    gate = threading.Event()
    rt, built, _ = _runtime(tmp_path, gate=gate)
    gate.set()
    rt.ensure_ready()
    gate.clear()
    p_b = _make_paths(tmp_path / "b", "b")
    p_c = _make_paths(tmp_path / "c", "c")
    (tmp_path / "b").mkdir(exist_ok=True)
    (tmp_path / "c").mkdir(exist_ok=True)
    rt.set_target_paths(p_b)
    f_b = rt.start_preload()
    rt.set_target_paths(p_c)
    f_c = rt.start_preload()
    gate.set()
    if f_b is not None:
        f_b.result(timeout=5)
    assert f_c is not None
    r_c = f_c.result(timeout=5)
    # Latest ensure should attach C
    ready = rt.ensure_ready()
    assert ready.pipeline_identity == make_pipeline_identity(
        p_c, device="cuda:0", dtype="bfloat16"
    ).digest
    assert rt.session.attached_identity == ready.pipeline_identity


def test_shutdown_rejects_preload(tmp_path: Path) -> None:
    rt, _, _ = _runtime(tmp_path)
    rt.shutdown(wait_seconds=0.2)
    with pytest.raises(RuntimeShutdownError):
        rt.start_preload()
    with pytest.raises(RuntimeShutdownError):
        rt.ensure_ready()


def test_concurrent_ensure_ready_one_load(tmp_path: Path) -> None:
    gate = threading.Event()
    rt, _, load_count = _runtime(tmp_path, gate=gate)
    results: list[object] = []
    errors: list[BaseException] = []

    def worker() -> None:
        try:
            results.append(rt.ensure_ready())
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(5)]
    for t in threads:
        t.start()
    time.sleep(0.05)
    gate.set()
    for t in threads:
        t.join(timeout=5)
    assert not errors
    assert load_count[0] == 1
    assert len(results) == 5


def test_failed_then_concurrent_retry_single_load(tmp_path: Path) -> None:
    remaining = [1]

    def loader(*_a: object, **_k: object) -> _FakePipe:
        if remaining[0] > 0:
            remaining[0] -= 1
            raise RuntimeError("once")
        return _FakePipe(label="ok")

    session = DiffusersLoraSession(
        _make_paths(tmp_path),
        pipeline_loader=loader,
        torch_module=_FakeTorch(),
    )
    rt = PipelineRuntime(session)
    with pytest.raises(RuntimeError, match="once"):
        rt.ensure_ready()
    results: list[object] = []

    def worker() -> None:
        results.append(rt.ensure_ready(load_source="retry"))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert len(results) == 4
    assert rt.snapshot().state is RuntimeState.READY


def test_lock_order_status_readable_during_load(tmp_path: Path) -> None:
    gate = threading.Event()
    rt, _, _ = _runtime(tmp_path, gate=gate)
    f = rt.start_preload()
    assert f is not None
    # Must not need inference_lock to read status
    snap = rt.snapshot()
    assert snap.state is RuntimeState.LOADING
    gate.set()
    f.result(timeout=5)


def test_ensure_ready_then_generation_bump_requires_reconfirm(tmp_path: Path) -> None:
    rt, _, _ = _runtime(tmp_path)
    ready = rt.ensure_ready()
    other = _make_paths(tmp_path / "z", "z")
    rt.set_target_paths(other)
    with rt.inference_lock:
        assert rt.confirm_ready_for_inference(ready) is False


def test_dispose_discarded_candidate_failure_keeps_attached(tmp_path: Path) -> None:
    gate = threading.Event()
    rt, _, _ = _runtime(tmp_path, gate=gate)
    gate.set()
    rt.ensure_ready()
    kept = rt.session.get_attached_pipeline()
    assert kept is not None
    gate.clear()
    rt.set_target_paths(_make_paths(tmp_path / "d2", "d2"))
    f = rt.start_preload()
    assert f is not None
    rt.set_target_paths(_make_paths(tmp_path / "d3", "d3"))

    def failing_dispose(pipe: object) -> None:
        if pipe is not kept:
            raise RuntimeError("dispose-fail")

    rt.session.dispose_pipeline = failing_dispose  # type: ignore[method-assign]
    gate.set()
    result = f.result(timeout=5)
    assert result.attached is False
    assert rt.session.get_attached_pipeline() is kept
    rt.shutdown(wait_seconds=0.2)


def test_service_confirm_retry_is_bounded(tmp_path: Path) -> None:
    from dorofill.backends.base import BackendGenerateRequest
    from dorofill.generation import GenerationService
    from dorofill.inference.pipeline_runtime import MAX_ENSURE_RETRIES
    from dorofill.prompt import BuiltPrompt
    from dorofill.registry import CharacterRegistry

    paths = _make_paths(tmp_path)
    session = DiffusersLoraSession(
        paths,
        pipeline_loader=lambda *_a, **_k: _FakePipe(label="p"),
        torch_module=_FakeTorch(),
    )
    registry = CharacterRegistry()
    chars = Path(__file__).resolve().parents[1] / "characters"
    registry.load(chars)
    service = GenerationService(
        registry, diffusers_paths=paths, diffusers_session=session
    )
    assert service.pipeline_runtime is not None
    service.pipeline_runtime.ensure_ready()

    def always_false(_ready: object) -> bool:
        return False

    service.pipeline_runtime.confirm_ready_for_inference = always_false  # type: ignore[method-assign]
    char = registry.get("doro")
    req = BackendGenerateRequest(
        character=char,
        prompt=BuiltPrompt(
            character_id="doro",
            positive="p",
            negative="n",
        ),
        width=64,
        height=64,
        seed=1,
        steps=1,
        guidance_scale=1.0,
        lora_weight=1.0,
    )
    with pytest.raises(RuntimeError, match="retry limit|generation changed"):
        service._invoke_backend_generate(service.local_backend, req)  # noqa: SLF001
    assert MAX_ENSURE_RETRIES >= 1
