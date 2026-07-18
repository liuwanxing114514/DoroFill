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
        self._lock = threading.Lock()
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
            return _call_release(self.local_backend)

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
        character = self.registry.get(request.character_id)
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
        with self._lock:
            return self._generate_unlocked(request)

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
        _call_release(old)
        self.local_backend = new_local
        self._diffusers_paths = stored
        if diffusers_session is not None:
            self._diffusers_session = diffusers_session
        self.checker = LocalCapabilityChecker(paths=self._diffusers_paths)
        self.probe = EnvironmentProbe(
            self.checker, local_engine=self._local_engine.value
        )
        self.router = BackendRouter(self.local_backend, self.cloud_backend)

    def _generate_unlocked(self, request: GenerateRequest) -> GenerateResult:
        character = self.registry.get(request.character_id)
        # 有预览快照时严格使用 override，禁止隐式重新拼装 PromptBuilder。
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
            return self._mock_result(
                character, built, width=width, height=height, seed=seed
            )

        decision = self.router.select(
            character, TASK_TEXT_TO_IMAGE, mode=mode
        )
        capability: CapabilityReport | None = None

        if decision.needs_setup:
            if self.mock:
                return self._mock_result(
                    character,
                    built,
                    width=width,
                    height=height,
                    seed=seed,
                    capability=capability,
                    note=f"路由需配置，回退 mock: {decision.reason}",
                )
            return GenerateResult(
                image=None,
                prompt=built,
                seed=seed,
                width=width,
                height=height,
                backend="setup",
                capability=capability,
                error=decision.reason,
                route_reason=decision.reason,
                setup_steps=decision.setup_steps,
            )

        backend = decision.backend
        assert backend is not None
        try:
            image = backend.generate(
                BackendGenerateRequest(
                    character=character,
                    prompt=built,
                    width=width,
                    height=height,
                    seed=seed,
                    steps=steps,
                    guidance_scale=cfg,
                    lora_weight=lora_weight,
                )
            )
            return GenerateResult(
                image=image,
                prompt=built,
                seed=seed,
                width=width,
                height=height,
                backend=backend.backend_id,
                capability=capability,
                error=None,
                route_reason=decision.reason,
            )
        except (SetupRequired, RuntimeError, OSError, ValueError) as exc:
            msg = str(exc)
            if self.mock:
                return self._mock_result(
                    character,
                    built,
                    width=width,
                    height=height,
                    seed=seed,
                    capability=capability,
                    note=f"生成失败后回退 mock: {type(exc).__name__}",
                )
            return GenerateResult(
                image=None,
                prompt=built,
                seed=seed,
                width=width,
                height=height,
                backend=backend.backend_id,
                capability=capability,
                error=msg,
                route_reason=decision.reason,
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
