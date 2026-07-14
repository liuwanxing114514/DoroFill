"""生成请求、比例预设与单并发本地文生图服务。"""

from __future__ import annotations

import io
import logging
import threading
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from dorofill.comfyui.capability import CapabilityChecker, CapabilityReport
from dorofill.comfyui.client import ComfyUIClient, ComfyUIError
from dorofill.comfyui.workflow import inject_txt2img_params, load_workflow
from dorofill.models import CharacterPackage
from dorofill.prompt import BuiltPrompt, PromptBuilder
from dorofill.registry import CharacterRegistry

LOGGER = logging.getLogger(__name__)

# 比例标签 → (width, height)；键同时用于 Gradio 下拉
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

    @property
    def ok(self) -> bool:
        return self.error is None and self.image is not None


class GenerationService:
    """角色无关的文生图服务：并发=1；支持 ComfyUI 与 mock。"""

    def __init__(
        self,
        registry: CharacterRegistry,
        client: ComfyUIClient,
        *,
        workflow_root: Path,
        mock: bool = False,
        mock_force: bool = False,
    ) -> None:
        self.registry = registry
        self.client = client
        self.workflow_root = Path(workflow_root)
        # mock：真机未就绪时回退占位图；mock_force：始终占位、不调 ComfyUI
        self.mock = mock
        self.mock_force = mock_force
        self.checker = CapabilityChecker(client, self.workflow_root)
        self._lock = threading.Lock()

    def check(self, character_id: str) -> CapabilityReport:
        character = self.registry.get(character_id)
        return self.checker.check_character(
            character,
            require_lora_file=not self.mock_force,
            skip_network=self.mock_force,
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
        """串行执行；UI 侧另设 queue concurrency=1。"""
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

        if self.mock_force:
            return self._mock_result(
                character, built, width=width, height=height, seed=seed
            )

        capability = self.checker.check_character(
            character, require_lora_file=True
        )
        if capability.ready:
            try:
                image = self._run_comfy(
                    character,
                    built,
                    capability=capability,
                    width=width,
                    height=height,
                    seed=seed,
                    steps=steps,
                    cfg=cfg,
                    lora_weight=lora_weight,
                )
                return GenerateResult(
                    image=image,
                    prompt=built,
                    seed=seed,
                    width=width,
                    height=height,
                    backend="local_comfyui",
                    capability=capability,
                    error=None,
                )
            except ComfyUIError as exc:
                if self.mock:
                    return self._mock_result(
                        character,
                        built,
                        width=width,
                        height=height,
                        seed=seed,
                        capability=capability,
                        note=f"ComfyUI 失败后回退 mock: {exc}",
                    )
                return GenerateResult(
                    image=None,
                    prompt=built,
                    seed=seed,
                    width=width,
                    height=height,
                    backend="local_comfyui",
                    capability=capability,
                    error=str(exc),
                )

        if self.mock:
            return self._mock_result(
                character,
                built,
                width=width,
                height=height,
                seed=seed,
                capability=capability,
                note=f"本地未就绪，回退 mock: {capability.summary()}",
            )

        return GenerateResult(
            image=None,
            prompt=built,
            seed=seed,
            width=width,
            height=height,
            backend="local_comfyui",
            capability=capability,
            error=capability.summary(),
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
        )

    def _run_comfy(
        self,
        character: CharacterPackage,
        built: BuiltPrompt,
        *,
        capability: CapabilityReport,
        width: int,
        height: int,
        seed: int,
        steps: int,
        cfg: float,
        lora_weight: float,
    ) -> Image.Image:
        local = character.backends.local_comfyui
        if local is None:
            raise ComfyUIError("character missing local_comfyui backend")
        if not capability.checkpoint_name or not capability.lora_name:
            raise ComfyUIError("capability missing checkpoint/lora names")

        template = load_workflow(
            self.checker.resolve_workflow_path(local.workflow)
        )
        prompt_graph = inject_txt2img_params(
            template,
            checkpoint_name=capability.checkpoint_name,
            lora_name=capability.lora_name,
            lora_weight=lora_weight,
            positive=built.positive,
            negative=built.negative,
            width=width,
            height=height,
            seed=seed,
            steps=steps,
            cfg=cfg,
        )
        prompt_id = self.client.queue_prompt(prompt_graph)
        refs = self.client.wait_for_images(prompt_id)
        raw = self.client.download_image(refs[0])
        return Image.open(io.BytesIO(raw)).convert("RGB")


def render_mock_image(
    *,
    character: CharacterPackage,
    prompt: BuiltPrompt,
    width: int,
    height: int,
    seed: int,
) -> Image.Image:
    """无 ComfyUI 时的验收图：标注角色与 seed，不调用云 API。"""
    img = Image.new("RGB", (width, height), color=(255, 236, 242))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except OSError:
        font = None

    lines = [
        "DoroFill mock (no ComfyUI)",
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
