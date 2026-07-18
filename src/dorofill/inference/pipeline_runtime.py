"""Thread-safe Pipeline load/warmup/attach authority (single-flight).

Global lock order across GenerationService + PipelineRuntime:

  _generate_gate -> service._lock -> inference_lock -> state_lock

When both Runtime locks are needed:
  inference_lock -> state_lock -> release state_lock -> release inference_lock

Never acquire inference_lock while holding state_lock.
Never acquire service._lock while holding inference_lock or state_lock.

``service._lock``: short mutations / prepare snapshot only.
``_generate_gate``: one generate() at a time (may wait ensure_ready).
``inference_lock``: formal local inference + attach/LoRA.
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from dorofill.inference.diffusers_lora import (
    BUILD_CONFIG_VERSION,
    DiffusersLoraSession,
    DiffusersPaths,
    WarmupResult,
)

LOGGER = logging.getLogger(__name__)

MAX_ENSURE_RETRIES = 3


class RuntimeState(str, Enum):
    UNLOADED = "unloaded"
    LOADING = "loading"
    WARMING = "warming"
    READY = "ready"
    FAILED = "failed"


class RuntimeShutdownError(RuntimeError):
    """Raised when Runtime rejects work after shutdown."""


@dataclass(frozen=True, slots=True)
class PipelineIdentity:
    """Stable, desensitized identity for a Pipeline configuration."""

    digest: str
    checkpoint_norm: str
    config_norm: str
    device_type: str
    dtype: str
    build_version: str

    @property
    def key(self) -> str:
        return self.digest


@dataclass(frozen=True, slots=True)
class ReadyPipeline:
    pipeline_generation: int
    pipeline_identity: str
    pipeline_reused: bool


@dataclass(frozen=True, slots=True)
class LoadResult:
    generation: int
    attached: bool
    discarded_reason: str | None
    warmup_attempted: bool
    warmup_succeeded: bool
    error: str | None = None
    identity_digest: str | None = None


@dataclass(frozen=True, slots=True)
class RuntimeSnapshot:
    state: RuntimeState
    last_error: str | None
    warmup_attempted: bool
    warmup_succeeded: bool
    pipeline_generation: int
    target_identity: str | None
    attached_identity: str | None
    target_ready: bool
    status_label: str


def normalize_path(path: Path | str) -> str:
    return str(Path(path).expanduser().resolve())


def make_pipeline_identity(
    paths: DiffusersPaths,
    *,
    device: str,
    dtype: str,
    build_version: str = BUILD_CONFIG_VERSION,
) -> PipelineIdentity:
    ckpt = normalize_path(paths.checkpoint)
    cfg = normalize_path(paths.config_dir)
    device_type = str(device).split(":", 1)[0]
    material = "|".join(
        (ckpt, cfg, device_type, str(dtype), str(build_version))
    )
    digest = hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]
    return PipelineIdentity(
        digest=digest,
        checkpoint_norm=ckpt,
        config_norm=cfg,
        device_type=device_type,
        dtype=str(dtype),
        build_version=str(build_version),
    )


def status_label_for(snapshot: RuntimeSnapshot) -> str:
    if snapshot.state is RuntimeState.LOADING:
        return "后台加载中"
    if snapshot.state is RuntimeState.WARMING:
        return "模型预热中"
    if snapshot.state is RuntimeState.READY and snapshot.target_ready:
        if snapshot.warmup_attempted and not snapshot.warmup_succeeded:
            # Loaded + attachable, but first-forward warmup did not complete.
            return "模型已加载（预热已跳过）"
        return "模型已就绪"
    if snapshot.state is RuntimeState.FAILED:
        if snapshot.attached_identity and not snapshot.target_ready:
            return "新模型加载失败，原模型仍驻留"
        return "后台加载失败，将在生成时重试"
    if snapshot.attached_identity and not snapshot.target_ready:
        return "模型未加载"
    return "模型未加载"


class PipelineRuntime:
    """Sole authority for pipeline load / warmup / wait / retry / release state."""

    def __init__(
        self,
        session: DiffusersLoraSession,
        *,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        self._session = session
        self._state_lock = threading.Lock()
        # RLock: Service may hold it while Backend re-enters for LoRA + generate.
        self._inference_lock = threading.RLock()
        self._executor = executor or ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="dorofill-pipe"
        )
        self._owns_executor = executor is None

        self._generation = 0
        self._state = RuntimeState.UNLOADED
        self._shutdown = False
        self._last_error: str | None = None
        self._warmup_attempted = False
        self._warmup_succeeded = False
        self._load_attempt = 0

        self._target_identity: PipelineIdentity | None = make_pipeline_identity(
            session.paths,
            device=session.device_str,
            dtype=session.dtype_name,
        )
        self._ready_for_target = False

        self._future: Future[LoadResult] | None = None
        self._future_generation: int | None = None
        self._future_identity: str | None = None

    @property
    def session(self) -> DiffusersLoraSession:
        return self._session

    @property
    def inference_lock(self) -> threading.RLock:
        return self._inference_lock

    @property
    def pipeline_generation(self) -> int:
        with self._state_lock:
            return self._generation

    def snapshot(self) -> RuntimeSnapshot:
        with self._state_lock:
            target = self._target_identity.key if self._target_identity else None
            attached = self._session.attached_identity
            snap = RuntimeSnapshot(
                state=self._state,
                last_error=self._last_error,
                warmup_attempted=self._warmup_attempted,
                warmup_succeeded=self._warmup_succeeded,
                pipeline_generation=self._generation,
                target_identity=target,
                attached_identity=attached,
                target_ready=bool(
                    self._ready_for_target
                    and self._state is RuntimeState.READY
                    and attached == target
                ),
                status_label="",
            )
        return RuntimeSnapshot(
            state=snap.state,
            last_error=snap.last_error,
            warmup_attempted=snap.warmup_attempted,
            warmup_succeeded=snap.warmup_succeeded,
            pipeline_generation=snap.pipeline_generation,
            target_identity=snap.target_identity,
            attached_identity=snap.attached_identity,
            target_ready=snap.target_ready,
            status_label=status_label_for(snap),
        )

    def start_preload(self, *, load_source: str = "preload") -> Future[LoadResult] | None:
        """Kick a background load for the current target. Single-flight."""
        with self._state_lock:
            if self._shutdown:
                raise RuntimeShutdownError("runtime is shut down")
            if self._ready_for_target and self._state is RuntimeState.READY:
                return None
            if (
                self._future is not None
                and not self._future.done()
                and self._future_generation == self._generation
            ):
                return self._future
            return self._start_load_locked(load_source=load_source)

    def ensure_ready(self, *, load_source: str = "generate") -> ReadyPipeline:
        """Block until target config is ready or raise."""
        for _ in range(MAX_ENSURE_RETRIES + 1):
            future: Future[LoadResult] | None
            generation: int
            identity: PipelineIdentity | None
            reused = False
            with self._state_lock:
                if self._shutdown:
                    raise RuntimeShutdownError("runtime is shut down")
                generation = self._generation
                identity = self._target_identity
                if (
                    self._ready_for_target
                    and self._state is RuntimeState.READY
                    and identity is not None
                    and self._session.attached_identity == identity.key
                    and self._session.attached_generation == generation
                ):
                    reused = True
                    future = None
                else:
                    if (
                        self._future is not None
                        and not self._future.done()
                        and self._future_generation == generation
                    ):
                        future = self._future
                    else:
                        source = load_source
                        if self._state is RuntimeState.FAILED:
                            source = "retry"
                        future = self._start_load_locked(load_source=source)

            if reused and identity is not None:
                return ReadyPipeline(
                    pipeline_generation=generation,
                    pipeline_identity=identity.key,
                    pipeline_reused=True,
                )

            assert future is not None
            result = future.result()
            with self._state_lock:
                if self._shutdown:
                    raise RuntimeShutdownError("runtime is shut down")
                if result.generation != self._generation:
                    # Stale load; loop and retry against new target.
                    continue
                if result.error and not result.attached:
                    raise RuntimeError(result.error)
                if (
                    self._ready_for_target
                    and self._state is RuntimeState.READY
                    and self._target_identity is not None
                    and self._session.attached_identity == self._target_identity.key
                ):
                    return ReadyPipeline(
                        pipeline_generation=self._generation,
                        pipeline_identity=self._target_identity.key,
                        pipeline_reused=False,
                    )
                if result.discarded_reason:
                    continue
                if result.error:
                    raise RuntimeError(result.error)
            # Not ready yet; retry loop.
        raise RuntimeError("ensure_ready exceeded retry limit while configuration changed")

    def confirm_ready_for_inference(self, ready: ReadyPipeline) -> bool:
        """Call under inference_lock before formal generate."""
        with self._state_lock:
            if self._shutdown:
                return False
            if not self._ready_for_target or self._state is not RuntimeState.READY:
                return False
            if self._generation != ready.pipeline_generation:
                return False
            if self._target_identity is None:
                return False
            if self._target_identity.key != ready.pipeline_identity:
                return False
            if self._session.attached_identity != ready.pipeline_identity:
                return False
            if self._session.attached_generation != ready.pipeline_generation:
                return False
            return True

    def set_target_paths(self, paths: DiffusersPaths) -> int:
        """Update target config and invalidate readiness (does not wait on inference)."""
        with self._state_lock:
            if self._shutdown:
                raise RuntimeShutdownError("runtime is shut down")
            self._session.update_paths(paths)
            self._generation += 1
            self._target_identity = make_pipeline_identity(
                paths,
                device=self._session.device_str,
                dtype=self._session.dtype_name,
            )
            self._ready_for_target = False
            self._last_error = None
            self._warmup_attempted = False
            self._warmup_succeeded = False
            self._state = RuntimeState.UNLOADED
            self._future = None
            self._future_generation = None
            self._future_identity = None
            LOGGER.info(
                "pipeline_generation=%s target_identity=%s (paths updated)",
                self._generation,
                self._target_identity.digest,
            )
            return self._generation

    def release_attached(self) -> None:
        """Detach and dispose current pipe. Lock order: inference -> state."""
        with self._inference_lock:
            with self._state_lock:
                if self._shutdown:
                    # Still allow release during shutdown path.
                    pass
                self._generation += 1
                self._ready_for_target = False
                self._state = RuntimeState.UNLOADED
                self._warmup_attempted = False
                self._warmup_succeeded = False
                self._future = None
                self._future_generation = None
                self._future_identity = None
            pipe = self._session.detach_pipeline()
        self._session.dispose_pipeline(pipe)

    def shutdown(self, *, wait_seconds: float = 0.5) -> None:
        """Stop accepting work; detach and dispose; shut executor."""
        with self._state_lock:
            self._shutdown = True
            self._generation += 1
            self._ready_for_target = False
            self._state = RuntimeState.UNLOADED
            future = self._future
            self._future = None
        if future is not None and not future.done():
            try:
                future.result(timeout=wait_seconds)
            except Exception:  # noqa: BLE001
                LOGGER.warning("shutdown: in-flight load did not finish cleanly", exc_info=True)
        with self._inference_lock:
            pipe = self._session.detach_pipeline()
            with self._state_lock:
                self._ready_for_target = False
        self._session.dispose_pipeline(pipe)
        if self._owns_executor:
            self._executor.shutdown(wait=False, cancel_futures=False)

    # --- internals ----------------------------------------------------

    def _start_load_locked(self, *, load_source: str) -> Future[LoadResult]:
        """Caller must hold state_lock."""
        assert not self._shutdown
        self._load_attempt += 1
        attempt = self._load_attempt
        generation = self._generation
        identity = self._target_identity
        assert identity is not None
        self._state = RuntimeState.LOADING
        self._ready_for_target = False
        self._last_error = None
        LOGGER.info(
            "preload_task_start load_source=%s load_attempt=%s pipeline_generation=%s "
            "identity=%s device_type=%s",
            load_source,
            attempt,
            generation,
            identity.digest,
            identity.device_type,
        )
        future = self._executor.submit(
            self._load_worker,
            generation,
            identity,
            attempt,
            load_source,
        )
        self._future = future
        self._future_generation = generation
        self._future_identity = identity.key
        return future

    def _load_worker(
        self,
        load_token: int,
        identity: PipelineIdentity,
        attempt: int,
        load_source: str,
    ) -> LoadResult:
        candidate: Any | None = None
        warmup = WarmupResult(attempted=False, succeeded=False, skipped_reason="not_run")
        try:
            with self._state_lock:
                if self._shutdown or load_token != self._generation:
                    return LoadResult(
                        generation=load_token,
                        attached=False,
                        discarded_reason="stale_before_build",
                        warmup_attempted=False,
                        warmup_succeeded=False,
                        identity_digest=identity.digest,
                    )
                self._state = RuntimeState.LOADING

            candidate = self._session.build_pipeline()

            with self._state_lock:
                if self._shutdown or load_token != self._generation:
                    discarded = "stale_after_build"
                else:
                    discarded = None
                    self._state = RuntimeState.WARMING
            if discarded:
                self._session.dispose_pipeline(candidate)
                candidate = None
                return LoadResult(
                    generation=load_token,
                    attached=False,
                    discarded_reason=discarded,
                    warmup_attempted=False,
                    warmup_succeeded=False,
                    identity_digest=identity.digest,
                )

            warmup = self._session.warmup_pipeline(candidate)
            if warmup.attempted and not warmup.succeeded:
                LOGGER.warning(
                    "warmup failed but candidate remains attachable reason=%s",
                    warmup.skipped_reason,
                )

            return self._try_attach_candidate(
                candidate,
                load_token=load_token,
                identity=identity,
                attempt=attempt,
                load_source=load_source,
                warmup=warmup,
            )
        except Exception as exc:  # noqa: BLE001
            if candidate is not None:
                try:
                    self._session.dispose_pipeline(candidate)
                except Exception:  # noqa: BLE001
                    LOGGER.warning("dispose candidate after build failure failed", exc_info=True)
            err = f"{type(exc).__name__}: {exc}"
            LOGGER.exception(
                "pipeline load failed load_source=%s load_attempt=%s pipeline_generation=%s",
                load_source,
                attempt,
                load_token,
            )
            with self._state_lock:
                if load_token == self._generation and not self._shutdown:
                    self._state = RuntimeState.FAILED
                    self._last_error = err
                    self._ready_for_target = False
                    # Keep any previously attached pipe; it is not valid for new target.
            return LoadResult(
                generation=load_token,
                attached=False,
                discarded_reason=None,
                warmup_attempted=warmup.attempted,
                warmup_succeeded=warmup.succeeded,
                error=err,
                identity_digest=identity.digest,
            )

    def _try_attach_candidate(
        self,
        candidate: Any,
        *,
        load_token: int,
        identity: PipelineIdentity,
        attempt: int,
        load_source: str,
        warmup: WarmupResult,
    ) -> LoadResult:
        old_pipe: Any | None = None
        attached = False
        discarded_reason: str | None = None
        # Lock order: inference -> state
        with self._inference_lock:
            allow = False
            with self._state_lock:
                if self._shutdown:
                    discarded_reason = "shutdown"
                elif load_token != self._generation:
                    discarded_reason = "token_mismatch"
                elif (
                    self._target_identity is None
                    or self._target_identity.key != identity.key
                ):
                    discarded_reason = "identity_mismatch"
                else:
                    allow = True
            if allow:
                prev_identity = self._session.attached_identity
                prev_generation = self._session.attached_generation
                old_pipe = self._session.attach_pipeline(
                    candidate,
                    identity=identity.key,
                    generation=load_token,
                )
                candidate = None  # ownership transferred to session
                with self._state_lock:
                    still_valid = (
                        not self._shutdown
                        and load_token == self._generation
                        and self._target_identity is not None
                        and self._target_identity.key == identity.key
                    )
                    if still_valid:
                        self._state = RuntimeState.READY
                        self._ready_for_target = True
                        self._last_error = None
                        self._warmup_attempted = warmup.attempted
                        self._warmup_succeeded = warmup.succeeded
                        attached = True
                        LOGGER.info(
                            "pipeline attached load_source=%s load_attempt=%s "
                            "pipeline_generation=%s identity=%s device_type=%s "
                            "warmup_ok=%s warmup_skipped_reason=%s",
                            load_source,
                            attempt,
                            load_token,
                            identity.digest,
                            identity.device_type,
                            warmup.succeeded,
                            warmup.skipped_reason,
                        )
                    else:
                        # Lost race: never leave a stale candidate mounted; restore prior.
                        attached = False
                        discarded_reason = "stale_after_attach"
                        self._ready_for_target = False
                        doomed = self._session.detach_pipeline()
                        if (
                            old_pipe is not None
                            and prev_identity is not None
                            and prev_generation is not None
                        ):
                            self._session.attach_pipeline(
                                old_pipe,
                                identity=prev_identity,
                                generation=prev_generation,
                            )
                            old_pipe = None
                        candidate = doomed

        # Dispose outside locks.
        if old_pipe is not None:
            try:
                self._session.dispose_pipeline(old_pipe)
            except Exception:  # noqa: BLE001
                LOGGER.warning("dispose replaced pipeline failed", exc_info=True)
        if candidate is not None and not attached:
            try:
                self._session.dispose_pipeline(candidate)
            except Exception:  # noqa: BLE001
                LOGGER.warning("dispose discarded candidate failed", exc_info=True)

        return LoadResult(
            generation=load_token,
            attached=attached,
            discarded_reason=discarded_reason,
            warmup_attempted=warmup.attempted,
            warmup_succeeded=warmup.succeeded,
            identity_digest=identity.digest,
        )
