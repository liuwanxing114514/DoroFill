"""本地 ComfyUI 后端适配器。"""

from __future__ import annotations

import io

from PIL import Image

from dorofill.backends.base import (
    TASK_TEXT_TO_IMAGE,
    BackendGenerateRequest,
    BackendSupport,
)
from dorofill.comfyui.capability import CapabilityChecker, CapabilityReport
from dorofill.comfyui.client import ComfyUIClient, ComfyUIError
from dorofill.comfyui.workflow import inject_txt2img_params, load_workflow
from dorofill.models import CharacterPackage


class LocalComfyBackend:
    backend_id = "local_comfyui"

    def __init__(
        self,
        client: ComfyUIClient,
        checker: CapabilityChecker,
    ) -> None:
        self.client = client
        self.checker = checker
        # supports() 刚通过的报告，供紧随其后的 generate() 复用，少一次 Comfy 探测
        self._ready_by_character: dict[str, CapabilityReport] = {}

    def is_healthy(self) -> bool:
        return self.client.health_check()

    def supports(
        self, character: CharacterPackage, task: str
    ) -> BackendSupport:
        if task != TASK_TEXT_TO_IMAGE:
            return BackendSupport(
                False,
                self.backend_id,
                reasons=(f"任务 {task} 暂不支持",),
                setup_steps=("MVP 仅支持 text_to_image",),
            )
        if not character.capabilities.text_to_image:
            return BackendSupport(
                False,
                self.backend_id,
                reasons=(f"角色 {character.id} 未声明 text_to_image",),
            )
        if character.backends.local_comfyui is None:
            return BackendSupport(
                False,
                self.backend_id,
                reasons=(f"角色 {character.id} 未声明 local_comfyui",),
                setup_steps=(
                    "在 character.json 中配置 backends.local_comfyui",
                ),
            )

        report = self.checker.check_character(character, require_lora_file=True)
        if report.ready:
            self._ready_by_character[character.id] = report
            return BackendSupport(True, self.backend_id)

        self._ready_by_character.pop(character.id, None)
        steps = (
            f"确认 ComfyUI 已启动：{self.client.base_url}",
            "安装所需 checkpoint 到 ComfyUI models/checkpoints",
            "安装角色 LoRA 到 ComfyUI models/loras（或使用模型管理导入）",
            "确认工作流文件存在",
        )
        return BackendSupport(
            False,
            self.backend_id,
            reasons=report.messages,
            setup_steps=steps,
        )

    def generate(self, request: BackendGenerateRequest) -> Image.Image:
        character = request.character
        local = character.backends.local_comfyui
        if local is None:
            raise ComfyUIError("character missing local_comfyui backend")

        report = self._ready_by_character.get(character.id)
        if (
            report is None
            or not report.ready
            or not report.checkpoint_name
            or not report.lora_name
        ):
            report = self.checker.check_character(
                character, require_lora_file=True
            )
            if report.ready:
                self._ready_by_character[character.id] = report

        if not report.ready or not report.checkpoint_name or not report.lora_name:
            raise ComfyUIError(report.summary())

        template = load_workflow(
            self.checker.resolve_workflow_path(local.workflow)
        )
        prompt_graph = inject_txt2img_params(
            template,
            checkpoint_name=report.checkpoint_name,
            lora_name=report.lora_name,
            lora_weight=request.lora_weight,
            positive=request.prompt.positive,
            negative=request.prompt.negative,
            width=request.width,
            height=request.height,
            seed=request.seed,
            steps=request.steps,
            cfg=request.guidance_scale,
        )
        prompt_id = self.client.queue_prompt(prompt_graph)
        refs = self.client.wait_for_images(prompt_id)
        raw = self.client.download_image(refs[0])
        return Image.open(io.BytesIO(raw)).convert("RGB")
