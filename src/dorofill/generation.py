"""生成请求、比例预设与单并发生成服务（本地 Diffusers / 云路由）。"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from dorofill.backends.base import TASK_TEXT_TO_IMAGE, BackendGenerateRequest
from dorofill.backends.huggingface import HuggingFaceInferenceBackend
from dorofill.backends.local_diffusers import LocalDiffusersBackend
from dorofill.credentials import SessionCredentialStore
from dorofill.errors import SetupRequired
from dorofill.inference.diffusers_lora import DiffusersPaths
from dorofill.inference.pipeline_runtime import (
    MAX_ENSURE_RETRIES,
    PipelineRuntime,
    RuntimeShutdownError,
)
from dorofill.models import CharacterPackage
from dorofill.prompt import BuiltPrompt, PromptBuilder
from dorofill.registry import CharacterRegistry
from dorofill.runtime.detect import EnvironmentProbe, EnvironmentReport, unconfigured_diffusers_paths
from dorofill.runtime.local_capability import CapabilityReport, LocalCapabilityChecker
from dorofill.runtime.local_engine import LocalEngine
from dorofill.runtime.modes import RuntimeMode
from dorofill.runtime.router import BackendRouter, RouteDecision

LOGGER = logging.getLogger(__name__)

ASPECT_RATIOS: dict[str, tuple[int, int]] = {
    "1:1": (1024, 1024),
    "3:4": (896, 1152),
    "4:3": (1152, 896),
    "16:9": (1344, 768),
    "9:16": (768, 1344),
}


@dataclass(frozen=True, slots=True)
class GenerateRequest:
    character_id: str
    user_input: str = ""
    emotion: str | None = None
    action: str | None = None
    seed: int = 0
    aspect_ratio: str = "1:1"
    steps: int | None = None
    guidance_scale: float | None = None
    lora_weight: float | None = None
    width: int | None = None
    height: int | None = None
    mode: RuntimeMode = RuntimeMode.AUTO
    prompt_override: BuiltPrompt | None = None
    # Frozen at Preview time; Generate must not re-query ConfigResolver/DB.
    character_override: CharacterPackage | None = None
    lora_path_override: Path | None = None


@dataclass(frozen=True, slots=True)
class GenerateResult:
    image: Image.Image | None
    prompt: BuiltPrompt
    seed: int
    width: int
    height: int
    backend: str
    capability: CapabilityReport | None
    error: str | None = None
    route_reason: str | None = None
    setup_steps: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.error is None and self.image is not None


@dataclass(frozen=True, slots=True)
class _PreparedGenerate:
    """Snapshot produced under short ``service._lock``; heavy work runs outside."""

    built: BuiltPrompt
    seed: int
    width: int
    height: int
    backend: Any | None
    backend_req: BackendGenerateRequest | None
    route_reason: str | None
    result: GenerateResult | None = None


def validate_diffusers_paths(paths: DiffusersPaths) -> DiffusersPaths:
    """Validate checkpoint + config_dir before constructing a Diffusers backend."""
    checkpoint = Path(paths.checkpoint)
    config_dir = Path(paths.config_dir)
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"Diffusers checkpoint not found: {checkpoint}"
        )
    index = config_dir / "model_index.json"
    if not index.is_file():
        raise FileNotFoundError(
            f"Diffusers config_dir missing model_index.json: {config_dir}"
        )
    return DiffusersPaths(checkpoint=checkpoint, config_dir=config_dir)


def _paths_equal(a: DiffusersPaths | None, b: DiffusersPaths | None) -> bool:
    if a is None or b is None:
        return a is b
    return (
        Path(a.checkpoint).resolve() == Path(b.checkpoint).resolve()
        and Path(a.config_dir).resolve() == Path(b.config_dir).resolve()
    )


def _call_release(backend: Any) -> dict[str, int | str] | None:
    release_fn = getattr(backend, "release", None)
    if callable(release_fn):
        result = release_fn()
        if isinstance(result, dict):
            return result
        return {}
    return None


def _build_local_backend(
    paths: DiffusersPaths | None,
    *,
    session: Any | None,
    allow_unconfigured: bool,
) -> tuple[LocalDiffusersBackend, DiffusersPaths | None]:
    if paths is None:
        if not allow_unconfigured:
            raise ValueError("diffusers_paths is required")
        placeholder = unconfigured_diffusers_paths()
        return (
            LocalDiffusersBackend(
                placeholder,
                session=session,
                require_cuda=False,
            ),
            None,
        )
    # Boot may inject paths that are not yet on disk (UI shows missing assets).
    try:
        validated = validate_diffusers_paths(paths)
    except FileNotFoundError:
        if not allow_unconfigured:
            raise
        return (
            LocalDiffusersBackend(
                DiffusersPaths(
                    checkpoint=Path(paths.checkpoint),
                    config_dir=Path(paths.config_dir),
                ),
                session=session,
                require_cuda=session is None,
            ),
            DiffusersPaths(
                checkpoint=Path(paths.checkpoint),
                config_dir=Path(paths.config_dir),
            ),
        )
    return (
        LocalDiffusersBackend(
            validated,
            session=session,
            require_cuda=session is None,
        ),
        validated,
    )


class GenerationService:
    """角色无关的文生图服务：并发=1；本地 Diffusers + BYOK 云兜底。

    ``RuntimeMode`` 控制本地/云路由偏好。
    LOCAL = Diffusers only；AUTO = Diffusers → Cloud；无 Comfy fallback。
    """

    def __init__(
        self,
        registry: CharacterRegistry,
        *,
        credentials: SessionCredentialStore | None = None,
        mock: bool = False,
        mock_force: bool = False,
        default_mode: RuntimeMode = RuntimeMode.AUTO,
        cloud_transport: Callable[..., bytes] | None = None,
        local_engine: LocalEngine | str = LocalEngine.DIFFUSERS,
        diffusers_paths: DiffusersPaths | None = None,
        diffusers_session: Any | None = None,
        # Deprecated kwargs accepted then ignored (M2.6 migration).
        client: Any = None,
        workflow_root: Path | str | None = None,
        comfy_url: str | None = None,
    ) -> None:
        if client is not None or workflow_root is not None or comfy_url is not None:
            LOGGER.warning(
                "config migration (M2.6): ignoring deprecated Comfy construct "
                "args (client/workflow_root/comfy_url)"
            )
        self.registry = registry
        self.credentials = credentials or SessionCredentialStore()
        self.mock = mock
        self.mock_force = mock_force
        self.default_mode = default_mode
        self._diffusers_session = diffusers_session
        # Short mutations (paths/release/prepare snapshot). Never wait on GPU here.
        self._lock = threading.Lock()
        # Serializes full generate() bodies (including local ensure_ready wait).
        # Distinct from ``_lock`` so path/status updates are not blocked by preload waits.
        self._generate_gate = threading.Lock()
        self._mode = default_mode

        # Migrate deprecated engine values; slot is always Diffusers.
        self._local_engine = LocalEngine.parse(local_engine)

        backend, stored_paths = _build_local_backend(
            diffusers_paths,
            session=diffusers_session,
            allow_unconfigured=True,
        )
        self._diffusers_paths = stored_paths
        self.local_backend: Any = backend
        self._pipeline_runtime: PipelineRuntime | None = None
        self._bind_pipeline_runtime()
        self.checker = LocalCapabilityChecker(paths=self._diffusers_paths)
        self.probe = EnvironmentProbe(
            self.checker, local_engine=self._local_engine.value
        )
        self.cloud_backend = HuggingFaceInferenceBackend(
            get_api_key=lambda: self.credentials.get("huggingface"),
            transport=cloud_transport,
        )
        self.router = BackendRouter(self.local_backend, self.cloud_backend)

    @property
    def mode(self) -> RuntimeMode:
        return self._mode

    @property
    def local_engine(self) -> LocalEngine:
        return self._local_engine

    @property
    def diffusers_paths(self) -> DiffusersPaths | None:
        return self._diffusers_paths

    def set_mode(self, mode: RuntimeMode) -> None:
        self._mode = mode

    def set_diffusers_paths(
        self,
        paths: DiffusersPaths | None,
        *,
        diffusers_session: Any | None = None,
    ) -> None:
        """Replace local Diffusers paths (transactional)."""
        with self._lock:
            self._set_diffusers_paths_unlocked(
                paths, diffusers_session=diffusers_session
            )

    def set_local_engine(
        self,
        engine: LocalEngine | str,
        *,
        paths: DiffusersPaths | None = None,
        diffusers_session: Any | None = None,
    ) -> None:
        """Compatibility shim: only Diffusers is accepted (comfy migrates)."""
        target = LocalEngine.parse(engine)
        if target is not LocalEngine.DIFFUSERS:
            raise ValueError(f"unsupported local engine: {target!r}")
        with self._lock:
            self._local_engine = LocalEngine.DIFFUSERS
            if paths is not None or diffusers_session is not None:
                self._set_diffusers_paths_unlocked(
                    paths if paths is not None else self._diffusers_paths,
                    diffusers_session=diffusers_session,
                )

    def release_local(self) -> dict[str, int | str] | None:
        """释放当前进程内 Diffusers 资源；不改变 ``local_engine``。幂等。"""
        with self._lock:
            if self._pipeline_runtime is not None:
                try:
                    self._pipeline_runtime.release_attached()
                except Exception:  # noqa: BLE001
                    LOGGER.warning("pipeline runtime release_attached failed", exc_info=True)
            return _call_release(self.local_backend)

    @property
    def pipeline_runtime(self) -> PipelineRuntime | None:
        return self._pipeline_runtime

    def preload_local_async(self) -> None:
        """Start background preload if a runtime is bound. No-op when unavailable."""
        runtime = self._pipeline_runtime
        if runtime is None:
            return
        if self.mock_force:
            return
        try:
            runtime.start_preload(load_source="preload")
        except RuntimeShutdownError:
            LOGGER.warning("preload skipped: runtime shut down")
        except Exception:  # noqa: BLE001
            LOGGER.exception("preload_local_async failed to start")

    def model_status_label(self) -> str:
        if self._pipeline_runtime is None:
            return "模型未加载"
        return self._pipeline_runtime.snapshot().status_label

    def shutdown_pipeline_runtime(self) -> None:
        if self._pipeline_runtime is not None:
            self._pipeline_runtime.shutdown(wait_seconds=0.5)

    def check(self, character_id: str) -> CapabilityReport:
        character = self.registry.get(character_id)
        return self.checker.check_character(
            character,
            require_lora_file=not self.mock_force,
            skip_network=True,
        )

    def probe_environment(
        self, character_id: str | None = None
    ) -> EnvironmentReport:
        character = (
            self.registry.get(character_id) if character_id else None
        )
        return self.probe.probe(character, skip_network=True)

    def route(
        self, character_id: str, *, mode: RuntimeMode | None = None
    ) -> RouteDecision:
        character = self.registry.get(character_id)
        return self.router.select(
            character,
            TASK_TEXT_TO_IMAGE,
            mode=mode or self._mode,
        )

    def build_prompt(self, request: GenerateRequest) -> BuiltPrompt:
        character = (
            request.character_override
            if request.character_override is not None
            else self.registry.get(request.character_id)
        )
        return PromptBuilder.build(
            character,
            user_input=request.user_input,
            emotion=request.emotion,
            action=request.action,
        )

    def resolve_size(
        self, request: GenerateRequest, character: CharacterPackage
    ) -> tuple[int, int]:
        if request.width and request.height:
            return int(request.width), int(request.height)
        if request.aspect_ratio in ASPECT_RATIOS:
            return ASPECT_RATIOS[request.aspect_ratio]
        return character.defaults.width, character.defaults.height

    def generate(self, request: GenerateRequest) -> GenerateResult:
        """Serialize generate requests; keep ``service._lock`` short.

        Global lock order:
          ``_generate_gate`` (optional outer) -> ``service._lock`` ->
          ``inference_lock`` -> ``state_lock``

        ``ensure_ready`` runs outside ``service._lock`` (still under
        ``_generate_gate``) so ``set_diffusers_paths`` / ``snapshot`` are not
        blocked by preload waits. Local inference uses ``inference_lock``.
        """
        with self._generate_gate:
            prepared = self._prepare_generate(request)
            if prepared.result is not None:
                return prepared.result
            assert prepared.backend is not None and prepared.backend_req is not None
            try:
                image = self._invoke_backend_generate(
                    prepared.backend, prepared.backend_req
                )
                return GenerateResult(
                    image=image,
                    prompt=prepared.built,
                    seed=prepared.seed,
                    width=prepared.width,
                    height=prepared.height,
                    backend=prepared.backend.backend_id,
                    capability=None,
                    error=None,
                    route_reason=prepared.route_reason,
                )
            except (SetupRequired, RuntimeError, OSError, ValueError) as exc:
                msg = str(exc)
                if self.mock:
                    character = self.registry.get(request.character_id)
                    return self._mock_result(
                        character,
                        prepared.built,
                        width=prepared.width,
                        height=prepared.height,
                        seed=prepared.seed,
                        note=f"生成失败后回退 mock: {type(exc).__name__}",
                    )
                return GenerateResult(
                    image=None,
                    prompt=prepared.built,
                    seed=prepared.seed,
                    width=prepared.width,
                    height=prepared.height,
                    backend=getattr(prepared.backend, "backend_id", "unknown"),
                    capability=None,
                    error=msg,
                    route_reason=prepared.route_reason,
                )

    def _set_diffusers_paths_unlocked(
        self,
        paths: DiffusersPaths | None,
        *,
        diffusers_session: Any | None,
    ) -> None:
        if paths is not None and _paths_equal(self._diffusers_paths, paths):
            if diffusers_session is not None:
                self._diffusers_session = diffusers_session
            return

        session = (
            diffusers_session
            if diffusers_session is not None
            else self._diffusers_session
        )
        new_local, stored = _build_local_backend(
            paths,
            session=session,
            allow_unconfigured=paths is None,
        )
        old = self.local_backend
        old_runtime = self._pipeline_runtime
        if old_runtime is not None:
            try:
                old_runtime.shutdown(wait_seconds=0.2)
            except Exception:  # noqa: BLE001
                LOGGER.warning("old pipeline runtime shutdown failed", exc_info=True)
        _call_release(old)
        self.local_backend = new_local
        self._diffusers_paths = stored
        if diffusers_session is not None:
            self._diffusers_session = diffusers_session
        self._bind_pipeline_runtime()
        self.checker = LocalCapabilityChecker(paths=self._diffusers_paths)
        self.probe = EnvironmentProbe(
            self.checker, local_engine=self._local_engine.value
        )
        self.router = BackendRouter(self.local_backend, self.cloud_backend)

    def _bind_pipeline_runtime(self) -> None:
        session = getattr(self.local_backend, "session", None)
        if session is None or not callable(getattr(session, "build_pipeline", None)):
            self._pipeline_runtime = None
            set_lock = getattr(self.local_backend, "set_inference_lock", None)
            if callable(set_lock):
                set_lock(None)
            return
        runtime = PipelineRuntime(session)
        self._pipeline_runtime = runtime
        set_lock = getattr(self.local_backend, "set_inference_lock", None)
        if callable(set_lock):
            set_lock(runtime.inference_lock)

    def _prepare_generate(self, request: GenerateRequest) -> _PreparedGenerate:
        """Short ``service._lock`` section: route + assemble; no GPU / ensure_ready."""
        with self._lock:
            character = (
                request.character_override
                if request.character_override is not None
                else self.registry.get(request.character_id)
            )
            built = (
                request.prompt_override
                if request.prompt_override is not None
                else self.build_prompt(request)
            )
            width, height = self.resolve_size(request, character)
            steps = (
                request.steps
                if request.steps is not None
                else character.defaults.steps
            )
            cfg = (
                request.guidance_scale
                if request.guidance_scale is not None
                else character.defaults.guidance_scale
            )
            lora_weight = (
                request.lora_weight
                if request.lora_weight is not None
                else character.model.default_weight
            )
            seed = int(request.seed)
            mode = request.mode if request.mode is not None else self._mode

            if self.mock_force:
                return _PreparedGenerate(
                    built=built,
                    seed=seed,
                    width=width,
                    height=height,
                    backend=None,
                    backend_req=None,
                    route_reason=None,
                    result=self._mock_result(
                        character, built, width=width, height=height, seed=seed
                    ),
                )

            decision = self.router.select(
                character, TASK_TEXT_TO_IMAGE, mode=mode
            )
            if decision.needs_setup:
                if self.mock:
                    return _PreparedGenerate(
                        built=built,
                        seed=seed,
                        width=width,
                        height=height,
                        backend=None,
                        backend_req=None,
                        route_reason=decision.reason,
                        result=self._mock_result(
                            character,
                            built,
                            width=width,
                            height=height,
                            seed=seed,
                            note=f"路由需配置，回退 mock: {decision.reason}",
                        ),
                    )
                return _PreparedGenerate(
                    built=built,
                    seed=seed,
                    width=width,
                    height=height,
                    backend=None,
                    backend_req=None,
                    route_reason=decision.reason,
                    result=GenerateResult(
                        image=None,
                        prompt=built,
                        seed=seed,
                        width=width,
                        height=height,
                        backend="setup",
                        capability=None,
                        error=decision.reason,
                        route_reason=decision.reason,
                        setup_steps=decision.setup_steps,
                    ),
                )

            backend = decision.backend
            assert backend is not None
            return _PreparedGenerate(
                built=built,
                seed=seed,
                width=width,
                height=height,
                backend=backend,
                backend_req=BackendGenerateRequest(
                    character=character,
                    prompt=built,
                    width=width,
                    height=height,
                    seed=seed,
                    steps=steps,
                    guidance_scale=cfg,
                    lora_weight=lora_weight,
                    lora_path=request.lora_path_override,
                ),
                route_reason=decision.reason,
            )

    def _invoke_backend_generate(
        self, backend: Any, req: BackendGenerateRequest
    ) -> Image.Image:
        """Local: ensure_ready outside service._lock, then inference_lock.

        Non-local backends are serialized with ``service._lock`` only around
        the backend call (no reverse lock order vs inference/state).
        """
        is_local = getattr(backend, "backend_id", None) == "local_diffusers"
        runtime = self._pipeline_runtime if is_local else None
        if runtime is None:
            with self._lock:
                return backend.generate(req)

        last_err: str | None = None
        for _ in range(MAX_ENSURE_RETRIES):
            try:
                # May wait on preload Future — must not hold service._lock.
                ready = runtime.ensure_ready(load_source="generate")
            except RuntimeShutdownError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_err = str(exc)
                break
            with runtime.inference_lock:
                if not runtime.confirm_ready_for_inference(ready):
                    last_err = "pipeline generation changed before inference"
                    continue
                return backend.generate(req)
        raise RuntimeError(
            last_err
            or "ensure_ready exceeded retry limit while configuration changed"
        )

    def _mock_result(
        self,
        character: CharacterPackage,
        built: BuiltPrompt,
        *,
        width: int,
        height: int,
        seed: int,
        capability: CapabilityReport | None = None,
        note: str | None = None,
    ) -> GenerateResult:
        if capability is None:
            capability = self.checker.check_character(
                character,
                require_lora_file=False,
                skip_network=True,
            )
        image = render_mock_image(
            character=character,
            prompt=built,
            width=width,
            height=height,
            seed=seed,
        )
        if note:
            LOGGER.info("%s", note)
        return GenerateResult(
            image=image,
            prompt=built,
            seed=seed,
            width=width,
            height=height,
            backend="mock",
            capability=capability,
            error=None,
            route_reason=note,
        )


def render_mock_image(
    *,
    character: CharacterPackage,
    prompt: BuiltPrompt,
    width: int,
    height: int,
    seed: int,
) -> Image.Image:
    """无推理后端时的验收图。"""
    img = Image.new("RGB", (width, height), color=(255, 236, 242))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except OSError:
        font = None

    lines = [
        "DoroFill mock (no backend)",
        f"character: {character.id}",
        f"seed: {seed}",
        f"size: {width}x{height}",
        f"positive: {prompt.positive[:180]}",
    ]
    y = max(24, height // 20)
    for line in lines:
        draw.text((40, y), line, fill=(90, 40, 70), font=font)
        y += 28
    cx, cy = width // 2, height // 2
    r = min(width, height) // 6
    draw.ellipse(
        (cx - r, cy - r, cx + r, cy + r), outline=(232, 90, 140), width=4
    )
    return img
