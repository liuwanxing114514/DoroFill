"""GPU / ComfyUI / 资产环境检测。"""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from dorofill.comfyui.capability import CapabilityChecker, CapabilityReport
from dorofill.comfyui.client import ComfyUIClient
from dorofill.models import CharacterPackage

LOGGER = logging.getLogger(__name__)

# 保守硬件提示（RUNTIME_AND_MODELS §3）；不作为硬拒绝依据
VRAM_HINTS: tuple[tuple[int | None, str], ...] = (
    (None, "无独显或未检测到 GPU：建议使用云 API；Prompt/加字/导出仍可在 CPU 使用。"),
    (8, "约 8 GB 显存：可尝试本地低分辨率生成，或改用云 API。"),
    (12, "约 12 GB 显存：SDXL + LoRA 通常可用。"),
    (16, "约 16 GB 显存：图片本地优先。"),
    (24, "约 24 GB+ 显存：图片本地优先，后续视频更合适。"),
)


@dataclass(frozen=True, slots=True)
class GpuInfo:
    available: bool
    name: str | None = None
    vram_mb: int | None = None
    backend: str | None = None  # cuda / rocm / directml / unknown
    note: str = ""


# 进程内缓存：GPU 在会话中几乎不变，避免每次点「检测」都 import torch
_GPU_CACHE: GpuInfo | None = None


@dataclass(frozen=True, slots=True)
class EnvironmentReport:
    """一次完整运行检测的汇总。"""

    gpu: GpuInfo
    comfy_url: str
    comfy_healthy: bool
    character_id: str | None
    local_capability: CapabilityReport | None
    vram_hint: str
    cpu_ok_for_prompt: bool = True
    messages: tuple[str, ...] = ()

    def summary(self) -> str:
        parts = list(self.messages)
        if self.gpu.available:
            vram = (
                f"{self.gpu.vram_mb} MB"
                if self.gpu.vram_mb is not None
                else "显存未知"
            )
            backend = f", {self.gpu.backend}" if self.gpu.backend else ""
            parts.append(
                f"GPU: {self.gpu.name or 'unknown'} ({vram}{backend})"
            )
        else:
            parts.append(self.gpu.note or "未检测到可用 GPU")
        parts.append(self.vram_hint)
        if self.comfy_healthy:
            parts.append(f"ComfyUI 已连接 ({self.comfy_url})")
        else:
            parts.append(f"ComfyUI 未连接 ({self.comfy_url})")
        if self.local_capability is not None:
            parts.append(self.local_capability.summary())
        parts.append(
            "CPU 仍可使用 Prompt 拼装"
            + ("；加字/PNG/GIF/ZIP 导出可在本机完成" if self.cpu_ok_for_prompt else "")
        )
        return " | ".join(parts)


@dataclass
class EnvironmentProbe:
    """聚合 GPU 提示、ComfyUI 健康与角色本地能力。"""

    client: ComfyUIClient
    checker: CapabilityChecker

    def probe(
        self,
        character: CharacterPackage | None = None,
        *,
        skip_network: bool = False,
    ) -> EnvironmentReport:
        gpu = detect_gpu()
        hint = vram_hint_for(gpu.vram_mb if gpu.available else None)
        messages: list[str] = []
        cap: CapabilityReport | None = None

        if skip_network:
            healthy = False
            messages.append("已跳过 ComfyUI 网络探测")
            if character is not None:
                cap = self.checker.check_character(
                    character, require_lora_file=False, skip_network=True
                )
        else:
            healthy = self.client.health_check()
            if character is not None:
                # check_character 内会再次健康检查并拉模型列表（有缓存）
                cap = self.checker.check_character(
                    character, require_lora_file=True, skip_network=False
                )
                healthy = cap.healthy or healthy

        return EnvironmentReport(
            gpu=gpu,
            comfy_url=self.client.base_url,
            comfy_healthy=healthy,
            character_id=character.id if character else None,
            local_capability=cap,
            vram_hint=hint,
            cpu_ok_for_prompt=True,
            messages=tuple(messages),
        )


def detect_gpu(*, force: bool = False) -> GpuInfo:
    """尽力探测 GPU；失败时不假装本地推理可用。结果进程内缓存。"""
    global _GPU_CACHE
    if _GPU_CACHE is not None and not force:
        return _GPU_CACHE
    _GPU_CACHE = _detect_gpu_uncached()
    return _GPU_CACHE


def clear_gpu_cache() -> None:
    global _GPU_CACHE
    _GPU_CACHE = None


def _detect_gpu_uncached() -> GpuInfo:
    try:
        import torch  # type: ignore[import-not-found]

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            vram_mb = int(getattr(props, "total_memory", 0) // (1024 * 1024)) or None
            name = torch.cuda.get_device_name(idx)
            backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
            return GpuInfo(
                available=True,
                name=name,
                vram_mb=vram_mb,
                backend=backend,
                note="via torch.cuda",
            )
    except Exception as exc:  # noqa: BLE001 — 探测失败回退即可
        LOGGER.debug("torch GPU probe skipped: %s", type(exc).__name__)

    nvidia = shutil.which("nvidia-smi")
    if nvidia:
        try:
            out = subprocess.check_output(
                [
                    nvidia,
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                timeout=3,
                text=True,
                stderr=subprocess.DEVNULL,
            )
            line = out.strip().splitlines()[0]
            name_part, mem_part = [p.strip() for p in line.split(",", 1)]
            return GpuInfo(
                available=True,
                name=name_part,
                vram_mb=int(float(mem_part)),
                backend="cuda",
                note="via nvidia-smi",
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.debug("nvidia-smi probe failed: %s", type(exc).__name__)

    return GpuInfo(
        available=False,
        note="未检测到独显 GPU；本地 SDXL 推理不可用，请用云 API 或安装/启动 ComfyUI+GPU",
    )


def vram_hint_for(vram_gb_or_mb: int | None) -> str:
    """``vram`` 以 MB 传入；小于等于 64 时按 GB 兼容换算。None=无 GPU。"""
    if vram_gb_or_mb is None:
        return VRAM_HINTS[0][1]
    mb = vram_gb_or_mb if vram_gb_or_mb > 64 else vram_gb_or_mb * 1024
    gb = mb / 1024.0
    chosen = VRAM_HINTS[0][1]
    for threshold_gb, text in VRAM_HINTS[1:]:
        if threshold_gb is not None and gb >= threshold_gb:
            chosen = text
    return chosen


def free_disk_bytes(path: Path) -> int:
    usage = shutil.disk_usage(path if path.exists() else path.parent)
    return int(usage.free)
