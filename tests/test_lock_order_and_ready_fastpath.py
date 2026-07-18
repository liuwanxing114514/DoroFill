"""Lock-order audit helpers + ready fast-path guarantees (mock, no GPU)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from dorofill.backends.base import BackendGenerateRequest
from dorofill.generation import GenerateRequest, GenerationService
from dorofill.inference.diffusers_lora import DiffusersLoraSession, DiffusersPaths
from dorofill.inference.pipeline_runtime import PipelineRuntime, status_label_for
from dorofill.prompt import BuiltPrompt
from dorofill.registry import CharacterRegistry
from dorofill.runtime.modes import RuntimeMode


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
    def __init__(self, *, label: str = "p") -> None:
        self.label = label
        self.vae_scale_factor = 8
        self.unet = SimpleNamespace(config=SimpleNamespace(sample_size=128))
        self.load_calls: list[str] = []
        self.infer_calls = 0

    def load_lora_weights(self, *_a: object, **kwargs: object) -> None:
        self.load_calls.append(str(kwargs.get("weight_name")))

    def set_adapters(self, names: list[str], adapter_weights: list[float]) -> None:
        pass

    def unload_lora_weights(self) -> None:
        pass

    def __call__(self, **kwargs: object) -> SimpleNamespace:
        if kwargs.get("output_type") == "latent":
            return SimpleNamespace(images=[], latents=object())
        self.infer_calls += 1
        time.sleep(0.05)
        return SimpleNamespace(images=[Image.new("RGB", (4, 4), color=(1, 2, 3))])


def _paths(root: Path, name: str = "m") -> DiffusersPaths:
    root.mkdir(parents=True, exist_ok=True)
    ckpt = root / f"{name}.safetensors"
    ckpt.write_bytes(b"x")
    cfg = root / f"{name}_cfg"
    cfg.mkdir(exist_ok=True)
    (cfg / "model_index.json").write_text("{}", encoding="utf-8")
    return DiffusersPaths(checkpoint=ckpt, config_dir=cfg)


def _session(tmp_path: Path, gate: threading.Event | None = None) -> DiffusersLoraSession:
    def loader(*_a: object, **_k: object) -> _FakePipe:
        if gate is not None:
            gate.wait(timeout=5)
        return _FakePipe()

    return DiffusersLoraSession(
        _paths(tmp_path),
        pipeline_loader=loader,
        torch_module=_FakeTorch(),
    )


def test_status_readable_while_background_load_blocked(tmp_path: Path) -> None:
    gate = threading.Event()
    rt = PipelineRuntime(_session(tmp_path, gate=gate))
    future = rt.start_preload()
    assert future is not None
    # Must not need service._lock or inference_lock.
    snap = rt.snapshot()
    assert snap.state.value == "loading"
    assert snap.status_label == "后台加载中"
    gate.set()
    future.result(timeout=5)
    rt.shutdown(wait_seconds=0.2)


def test_no_inference_to_service_lock_reverse_during_generate(tmp_path: Path) -> None:
    """While inference_lock is held, code must not take service._lock."""
    registry = CharacterRegistry()
    chars = Path(__file__).resolve().parents[1] / "characters"
    registry.load(chars)
    session = _session(tmp_path)
    doro = registry.get("doro")
    pkg = Path(doro.package_dir or "")
    lora_rel = doro.model.lora_path or "doro.safetensors"
    lora_path = pkg / lora_rel
    if not lora_path.is_file():
        lora_path.parent.mkdir(parents=True, exist_ok=True)
        lora_path.write_bytes(b"lora")

    class TrackingLock:
        def __init__(self, inf: threading.RLock) -> None:
            self._raw = threading.Lock()
            self._inf = inf
            self.violations: list[str] = []

        def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
            if getattr(self._inf, "_is_owned", lambda: False)():
                self.violations.append("inference_lock -> service._lock")
            if timeout >= 0:
                return self._raw.acquire(blocking, timeout)
            return self._raw.acquire(blocking)

        def release(self) -> None:
            self._raw.release()

        def __enter__(self) -> TrackingLock:
            self.acquire()
            return self

        def __exit__(self, *args: object) -> None:
            self.release()

    service = GenerationService(
        registry,
        diffusers_paths=_paths(tmp_path),
        diffusers_session=session,
        default_mode=RuntimeMode.LOCAL,
    )
    assert service.pipeline_runtime is not None
    tracker = TrackingLock(service.pipeline_runtime.inference_lock)
    service._lock = tracker  # type: ignore[assignment]
    service.pipeline_runtime.ensure_ready()

    req = BackendGenerateRequest(
        character=doro,
        prompt=BuiltPrompt(positive="p", negative="n", character_id="doro"),
        width=64,
        height=64,
        seed=1,
        steps=1,
        guidance_scale=1.0,
        lora_weight=1.0,
    )
    service._invoke_backend_generate(service.local_backend, req)  # noqa: SLF001
    assert tracker.violations == []
    service.shutdown_pipeline_runtime()


def test_path_switch_not_blocked_by_ensure_ready_wait(tmp_path: Path) -> None:
    gate = threading.Event()
    registry = CharacterRegistry()
    chars = Path(__file__).resolve().parents[1] / "characters"
    registry.load(chars)
    session = _session(tmp_path, gate=gate)
    service = GenerationService(
        registry,
        diffusers_paths=_paths(tmp_path),
        diffusers_session=session,
    )
    assert service.pipeline_runtime is not None
    # Kick preload that blocks in loader
    service.preload_local_async()
    time.sleep(0.05)

    switched = threading.Event()

    def switch() -> None:
        service.set_diffusers_paths(_paths(tmp_path / "other", "other"))
        switched.set()

    t = threading.Thread(target=switch)
    t.start()
    # set_diffusers_paths must complete without waiting for gated loader
    t.join(timeout=2)
    assert switched.is_set()
    assert t.is_alive() is False
    gate.set()
    service.shutdown_pipeline_runtime()


def test_ready_fast_path_no_rebuild_or_rewarm(tmp_path: Path) -> None:
    loads = [0]

    def loader(*_a: object, **_k: object) -> _FakePipe:
        loads[0] += 1
        return _FakePipe()

    session = DiffusersLoraSession(
        _paths(tmp_path),
        pipeline_loader=loader,
        torch_module=_FakeTorch(),
    )
    rt = PipelineRuntime(session)
    r1 = rt.ensure_ready()
    warm_flags = (rt.snapshot().warmup_attempted, rt.snapshot().warmup_succeeded)
    r2 = rt.ensure_ready()
    r3 = rt.ensure_ready()
    assert loads[0] == 1
    assert r2.pipeline_reused is True
    assert r3.pipeline_reused is True
    assert r1.pipeline_generation == r3.pipeline_generation
    assert (rt.snapshot().warmup_attempted, rt.snapshot().warmup_succeeded) == warm_flags
    # start_preload is no-op when ready
    assert rt.start_preload() is None
    rt.shutdown(wait_seconds=0.2)


def test_warmup_skipped_status_label(tmp_path: Path) -> None:
    from dorofill.inference.pipeline_runtime import RuntimeSnapshot, RuntimeState

    snap = RuntimeSnapshot(
        state=RuntimeState.READY,
        last_error=None,
        warmup_attempted=True,
        warmup_succeeded=False,
        pipeline_generation=1,
        target_identity="abc",
        attached_identity="abc",
        target_ready=True,
        status_label="",
    )
    assert status_label_for(snap) == "模型已加载（预热已跳过）"


def test_concurrent_local_generate_serialized(tmp_path: Path) -> None:
    registry = CharacterRegistry()
    chars = Path(__file__).resolve().parents[1] / "characters"
    registry.load(chars)
    doro = registry.get("doro")
    pkg = Path(doro.package_dir or "")
    lora_rel = doro.model.lora_path or "doro.safetensors"
    lora_path = pkg / lora_rel
    if not lora_path.is_file():
        lora_path.parent.mkdir(parents=True, exist_ok=True)
        lora_path.write_bytes(b"lora")

    active = [0]
    max_active = [0]
    lock = threading.Lock()

    class _CountingPipe(_FakePipe):
        def __call__(self, **kwargs: object) -> SimpleNamespace:
            if kwargs.get("output_type") == "latent":
                return SimpleNamespace(images=[], latents=object())
            with lock:
                active[0] += 1
                max_active[0] = max(max_active[0], active[0])
            try:
                time.sleep(0.08)
                return SimpleNamespace(
                    images=[Image.new("RGB", (4, 4), color=(1, 2, 3))]
                )
            finally:
                with lock:
                    active[0] -= 1

    session = DiffusersLoraSession(
        _paths(tmp_path),
        pipeline_loader=lambda *_a, **_k: _CountingPipe(),
        torch_module=_FakeTorch(),
    )
    service = GenerationService(
        registry,
        diffusers_paths=_paths(tmp_path),
        diffusers_session=session,
    )
    assert service.pipeline_runtime is not None
    service.pipeline_runtime.ensure_ready()
    req = BackendGenerateRequest(
        character=doro,
        prompt=BuiltPrompt(positive="p", negative="n", character_id="doro"),
        width=64,
        height=64,
        seed=1,
        steps=1,
        guidance_scale=1.0,
        lora_weight=1.0,
    )

    def worker() -> None:
        service._invoke_backend_generate(service.local_backend, req)  # noqa: SLF001

    threads = [threading.Thread(target=worker) for _ in range(3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert max_active[0] == 1
    service.shutdown_pipeline_runtime()
