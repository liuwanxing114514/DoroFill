"""本地后端能力检查：健康、工作流、checkpoint、LoRA。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from dorofill.comfyui.client import ComfyUIClient, ComfyUIError
from dorofill.models import CharacterPackage

# checkpoint_id → ComfyUI 中常见文件名候选（不含路径）
DEFAULT_CHECKPOINT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "animagine-xl-4": (
        "animagine-xl-4.0.safetensors",
        "animagineXL40_v4Opt.safetensors",
        "AnimagineXL40_v4.safetensors",
        "animagine-xl-4.0",
    ),
}


@dataclass(frozen=True, slots=True)
class CapabilityReport:
    """一次能力检查的结构化结果。"""

    healthy: bool
    workflow_ok: bool
    checkpoint_ok: bool
    lora_ok: bool
    checkpoint_name: str | None = None
    lora_name: str | None = None
    messages: tuple[str, ...] = ()
    ready: bool = False

    def summary(self) -> str:
        if self.ready:
            return (
                f"本地就绪: checkpoint={self.checkpoint_name}, "
                f"lora={self.lora_name}"
            )
        return "；".join(self.messages) if self.messages else "本地未就绪"


@dataclass(slots=True)
class CapabilityChecker:
    """检查角色声明的本地 ComfyUI 后端是否可跑通文生图。"""

    client: ComfyUIClient
    workflow_root: Path
    checkpoint_candidates: dict[str, tuple[str, ...]] = field(
        default_factory=lambda: dict(DEFAULT_CHECKPOINT_CANDIDATES)
    )

    def check_character(
        self,
        character: CharacterPackage,
        *,
        require_lora_file: bool = True,
        skip_network: bool = False,
    ) -> CapabilityReport:
        """``skip_network=True`` 时不访问 ComfyUI（mock_force / 纯离线提示）。"""
        messages: list[str] = []

        if not character.capabilities.text_to_image:
            return _fail(f"角色 {character.id} 未声明 text_to_image")

        local = character.backends.local_comfyui
        if local is None:
            return _fail(f"角色 {character.id} 未声明 local_comfyui 后端")

        workflow_path = self.resolve_workflow_path(local.workflow)
        workflow_ok = workflow_path.is_file()
        if not workflow_ok:
            messages.append(f"工作流缺失: {workflow_path}")

        if skip_network:
            lora_name, lora_ok, lora_msg = resolve_lora(
                character, [], require_file=require_lora_file
            )
            if lora_msg:
                messages.append(lora_msg)
            messages.append("已跳过 ComfyUI 网络探测")
            return CapabilityReport(
                healthy=False,
                workflow_ok=workflow_ok,
                checkpoint_ok=False,
                lora_ok=lora_ok,
                checkpoint_name=None,
                lora_name=lora_name,
                messages=tuple(messages),
                ready=False,
            )

        healthy = self.client.health_check()
        if not healthy:
            messages.append(
                f"ComfyUI 未连接 ({self.client.base_url})；"
                "请启动本地 ComfyUI 或使用 --mock"
            )

        checkpoint_name: str | None = None
        checkpoint_ok = False
        lora_name: str | None = None
        lora_ok = False

        if healthy:
            try:
                checkpoints = self.client.list_checkpoints()
                checkpoint_name = match_asset_name(
                    local.checkpoint_id,
                    checkpoints,
                    self.checkpoint_candidates.get(local.checkpoint_id, ()),
                )
                checkpoint_ok = checkpoint_name is not None
                if not checkpoint_ok:
                    messages.append(
                        f"未找到 checkpoint（id={local.checkpoint_id}）；"
                        f"ComfyUI 列表项数={len(checkpoints)}"
                    )

                loras = self.client.list_loras()
                lora_name, lora_ok, lora_msg = resolve_lora(
                    character,
                    loras,
                    require_file=require_lora_file,
                )
                if lora_msg:
                    messages.append(lora_msg)
            except ComfyUIError as exc:
                messages.append(str(exc))
        else:
            # 离线时仍解析本地 LoRA 路径，便于提示
            lora_name, lora_ok, lora_msg = resolve_lora(
                character, [], require_file=require_lora_file
            )
            if lora_msg:
                messages.append(lora_msg)

        ready = healthy and workflow_ok and checkpoint_ok and lora_ok
        if ready and not messages:
            messages.append("本地 ComfyUI 与所需资产就绪")

        return CapabilityReport(
            healthy=healthy,
            workflow_ok=workflow_ok,
            checkpoint_ok=checkpoint_ok,
            lora_ok=lora_ok,
            checkpoint_name=checkpoint_name,
            lora_name=lora_name,
            messages=tuple(messages),
            ready=ready,
        )

    def resolve_workflow_path(self, workflow_rel: str) -> Path:
        rel = Path(workflow_rel)
        if rel.is_absolute():
            return rel
        return (self.workflow_root / rel).resolve()


def _fail(message: str) -> CapabilityReport:
    return CapabilityReport(
        healthy=False,
        workflow_ok=False,
        checkpoint_ok=False,
        lora_ok=False,
        messages=(message,),
        ready=False,
    )


def match_asset_name(
    asset_id: str,
    available: list[str],
    candidates: tuple[str, ...] = (),
) -> str | None:
    """在 ComfyUI 模型名列表中匹配资产。

    优先精确/后缀匹配候选文件名，再对 ``asset_id`` 做不区分大小写的子串匹配。
    """
    if not available:
        return None

    # 一次 lower，避免候选循环里反复打字符串
    lower_map = {name.lower(): name for name in available}

    for cand in candidates:
        key = cand.lower()
        if key in lower_map:
            return lower_map[key]
        for lower_name, original in lower_map.items():
            if lower_name.endswith(key) or key in lower_name:
                return original

    needle = asset_id.lower().replace("_", "-")
    for lower_name, original in lower_map.items():
        hay = lower_name.replace("_", "-")
        if needle in hay or hay.startswith(needle):
            return original
    return None


def resolve_lora(
    character: CharacterPackage,
    comfy_loras: list[str],
    *,
    require_file: bool = True,
) -> tuple[str | None, bool, str | None]:
    """解析角色 LoRA 在 ComfyUI 中的名称。

    返回 ``(lora_name, ok, message)``。
    """
    lora_path = character.model.lora_path
    if not lora_path:
        return None, False, "角色未配置 model.lora_path（本阶段仅支持本地路径）"

    basename = Path(lora_path).name
    stem = Path(basename).stem
    package_dir = character.package_dir
    local_file = (
        Path(package_dir) / lora_path if package_dir else None
    )

    matched = match_asset_name(stem, comfy_loras, (basename, stem))
    if matched:
        return matched, True, None

    if local_file is not None and local_file.is_file():
        # 包内有文件但 Comfy 列表里没有：提示拷贝/软链，不擅自改用户目录
        if not comfy_loras:
            if require_file:
                return (
                    basename,
                    False,
                    f"检测到角色包 LoRA 文件 {local_file.name}，"
                    "但 ComfyUI loras 列表为空；请放入 models/loras",
                )
            return basename, True, None
        return (
            basename,
            False,
            f"角色包存在 {local_file.name}，但 ComfyUI 未列出同名 LoRA；"
            "请复制或链接到 ComfyUI/models/loras",
        )

    if not require_file:
        return basename, True, f"占位 LoRA（跳过文件检查）: {basename}"

    return basename, False, f"LoRA 文件缺失: {local_file or basename}"
