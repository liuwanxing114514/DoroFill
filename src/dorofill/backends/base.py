"""后端能力接口：按任务类型 + 角色 LoRA/工作流判断 supports。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable

from PIL import Image

from dorofill.models import CharacterPackage
from dorofill.prompt import BuiltPrompt

TASK_TEXT_TO_IMAGE = "text_to_image"


@dataclass(frozen=True, slots=True)
class BackendSupport:
    supported: bool
    backend_id: str
    reasons: tuple[str, ...] = ()
    setup_steps: tuple[str, ...] = ()

    def summary(self) -> str:
        if self.supported:
            return f"{self.backend_id}: 支持"
        # 防御：单元素括号漏写逗号时 reasons 会变成 str，join 会按字符切开
        reasons = self.reasons
        if isinstance(reasons, str):
            detail = reasons or "不支持"
        else:
            detail = "；".join(reasons) if reasons else "不支持"
        return f"{self.backend_id}: {detail}"


@dataclass(frozen=True, slots=True)
class BackendGenerateRequest:
    character: CharacterPackage
    prompt: BuiltPrompt
    width: int
    height: int
    seed: int
    steps: int
    guidance_scale: float
    lora_weight: float
    # Frozen absolute LoRA path from Preview; Generate must not re-resolve from DB.
    lora_path: Path | None = None


@runtime_checkable
class GenerationBackend(Protocol):
    """本地 / 云后端统一能力面。"""

    @property
    def backend_id(self) -> str: ...

    def is_healthy(self) -> bool: ...

    def supports(
        self, character: CharacterPackage, task: str
    ) -> BackendSupport: ...

    def generate(self, request: BackendGenerateRequest) -> Image.Image: ...
