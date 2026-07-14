"""生成请求、比例预设与单并发生成服务（本地 / 云路由）。"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from dorofill.backends.base import TASK_TEXT_TO_IMAGE, BackendGenerateRequest
from dorofill.backends.huggingface import HuggingFaceInferenceBackend
from dorofill.backends.local_comfy import LocalComfyBackend
from dorofill.comfyui.capability import CapabilityChecker, CapabilityReport
from dorofill.comfyui.client import ComfyUIClient, ComfyUIError
from dorofill.credentials import SessionCredentialStore
from dorofill.errors import SetupRequired
from dorofill.models import CharacterPackage
from dorofill.prompt import BuiltPrompt, PromptBuilder
from dorofill.registry import CharacterRegistry
from dorofill.runtime.detect import EnvironmentProbe, EnvironmentReport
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


class GenerationService:
    """角色无关的文生图服务：并发=1；本地优先 + BYOK 云兜底。"""

    def __init__(
        self,
        registry: CharacterRegistry,
        client: ComfyUIClient,
        *,
        workflow_root: Path,
        credentials: SessionCredentialStore | None = None,
        mock: bool = False,
        mock_force: bool = False,
        default_mode: RuntimeMode = RuntimeMode.AUTO,
        cloud_transport: Callable[..., bytes] | None = None,
    ) -> None:
        self.registry = registry
        self.client = client
        self.workflow_root = Path(workflow_root)
        self.credentials = credentials or SessionCredentialStore()
        self.mock = mock
        self.mock_force = mock_force
        self.default_mode = default_mode
        self.checker = CapabilityChecker(client, self.workflow_root)
        self.probe = EnvironmentProbe(client, self.checker)
        self.local_backend = LocalComfyBackend(client, self.checker)
        self.cloud_backend = HuggingFaceInferenceBackend(
            get_api_key=lambda: self.credentials.get("huggingface"),
            transport=cloud_transport,
        )
        self.router = BackendRouter(self.local_backend, self.cloud_backend)
        self._lock = threading.Lock()
        self._mode = default_mode

    @property
    def mode(self) -> RuntimeMode:
        return self._mode

    def set_mode(self, mode: RuntimeMode) -> None:
        self._mode = mode

    def set_comfy_url(self, url: str) -> None:
        self.client.base_url = url.rstrip("/")
        self.client.clear_model_cache()

    def check(self, character_id: str) -> CapabilityReport:
        character = self.registry.get(character_id)
        return self.checker.check_character(
            character,
            require_lora_file=not self.mock_force,
            skip_network=self.mock_force,
        )

    def probe_environment(
        self, character_id: str | None = None
    ) -> EnvironmentReport:
        character = (
            self.registry.get(character_id) if character_id else None
        )
        return self.probe.probe(
            character, skip_network=self.mock_force
        )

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

    def _generate_unlocked(self, request: GenerateRequest) -> GenerateResult:
        character = self.registry.get(request.character_id)
        built = self.build_prompt(request)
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
        # 不在此处再跑一遍能力检查：route/supports 与后端 generate 已覆盖；
        # 仅在需配置失败时从 decision 带出指引即可。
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
        except (ComfyUIError, SetupRequired, RuntimeError, OSError) as exc:
            # 异常信息禁止携带 Key；HF 适配器已处理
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
