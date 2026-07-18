"""设置页硬件指引按钮与顶栏短状态（纯函数，便于单测）。"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

from dorofill.hardware.models import HardwareReport

# 按钮打开本地说明书；说明书内含官方下载链接（非裸 Git 仓库首页）。
SETUP_GUIDE_FILES: dict[str, str] = {
    "pytorch_cuda": "pytorch_cuda.html",
    "rocm": "rocm.html",
    "vulkan": "vulkan.html",
    "huggingface": "huggingface.html",
}

# 说明书内引用的官方下载/安装入口（供测试与文档交叉核对）。
OFFICIAL_DOWNLOADS: dict[str, str] = {
    "nvidia_driver": "https://www.nvidia.com/Download/index.aspx",
    "pytorch_locally": "https://pytorch.org/get-started/locally/",
    "rocm_windows": "https://rocm.docs.amd.com/projects/install-on-windows/en/latest/",
    "amd_support": "https://www.amd.com/en/support",
    "sdcpp_releases": "https://github.com/leejet/stable-diffusion.cpp/releases",
    "huggingface_tokens": "https://huggingface.co/settings/tokens",
}


@dataclass(frozen=True, slots=True)
class SetupAction:
    key: str
    label: str
    guide_id: str
    enabled: bool
    hint: str = ""


def _gpus(report: HardwareReport | None) -> list[Any]:
    if report is None:
        return []
    return list(report.gpus)


def _has_vendor(report: HardwareReport | None, vendor: str) -> bool:
    return any(
        (g.vendor or "").lower() == vendor and not g.virtual for g in _gpus(report)
    )


def _has_physical_gpu(report: HardwareReport | None) -> bool:
    return any(not g.virtual for g in _gpus(report))


def action_buttons_for_report(report: HardwareReport | None) -> list[SetupAction]:
    """按硬件报告决定指引按钮启用状态。Hugging Face 常开。"""
    cuda_ok = _has_vendor(report, "nvidia")
    rocm_ok = _has_vendor(report, "amd")
    vulkan_ok = _has_physical_gpu(report)
    return [
        SetupAction(
            "pytorch_cuda",
            "CUDA / PyTorch 说明书",
            "pytorch_cuda",
            cuda_ok,
            "检测到 NVIDIA GPU" if cuda_ok else "未检测到可用的 NVIDIA GPU",
        ),
        SetupAction(
            "rocm",
            "ROCm 说明书",
            "rocm",
            rocm_ok,
            "检测到 AMD GPU" if rocm_ok else "未检测到 AMD GPU",
        ),
        SetupAction(
            "vulkan",
            "Vulkan 实验说明书",
            "vulkan",
            vulkan_ok,
            "可选实验路径" if vulkan_ok else "无物理 GPU，实验路径不可用",
        ),
        SetupAction(
            "huggingface",
            "Hugging Face 说明书",
            "huggingface",
            True,
            "在官网创建 Token 后粘贴到设置页",
        ),
    ]


def resolve_setup_guides_dir() -> Path | None:
    """定位安装说明书目录（源码 docs/ 或安装包 resources/）。"""
    here = Path(__file__).resolve()
    repo_root = here.parents[2]
    package_resources = here.parent / "_resources"
    candidates = [
        repo_root / "docs" / "setup-guides",
        package_resources / "setup-guides",
        Path(sys.executable).resolve().parent / "resources" / "setup-guides",
    ]
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(Path(meipass) / "resources" / "setup-guides")
    for path in candidates:
        if (path / "huggingface.html").is_file():
            return path
    return None


def resolve_setup_guide(guide_id: str) -> Path | None:
    filename = SETUP_GUIDE_FILES.get(guide_id)
    if not filename:
        return None
    root = resolve_setup_guides_dir()
    if root is None:
        return None
    path = root / filename
    return path if path.is_file() else None


def _summary_html(*, lead: str, gpu: str = "", backend: str = "", next_step: str = "") -> str:
    """设置页环境说明 HTML（次级正文色，非禁用灰）。"""
    parts = ['<div class="dorofill-setup-summary">']
    if lead:
        parts.append(f'<p class="dorofill-setup-lead">{escape(lead)}</p>')
    if gpu:
        parts.append(
            '<p class="dorofill-setup-line">'
            '<span class="k">显卡</span>'
            f'<span class="v">{escape(gpu)}</span></p>'
        )
    if backend:
        parts.append(
            '<p class="dorofill-setup-line">'
            '<span class="k">当前后端</span>'
            f'<span class="v">{escape(backend)}</span></p>'
        )
    if next_step:
        parts.append(
            f'<p class="dorofill-setup-next"><span class="k">下一步</span>'
            f"{escape(next_step)}</p>"
        )
    parts.append("</div>")
    return "".join(parts)


def summary_for_report(
    report: HardwareReport | None,
    decision: Any | None = None,
    *,
    detected: bool = False,
) -> str:
    """设置页顶部结论（HTML；先说状态，再说下一步）。"""
    if not detected or report is None:
        return _summary_html(
            lead="尚未检测。点「重新检测」，再按本机 GPU 打开对应说明书。"
        )

    gpu_names = [g.name for g in report.gpus if not g.virtual][:2]
    gpu_bit = "、".join(gpu_names) if gpu_names else "未发现可用 GPU"

    if decision is not None and getattr(decision, "backend", None) is not None:
        backend_id = decision.backend.backend_id
        if backend_id == "local_diffusers":
            return _summary_html(
                lead="本地 Diffusers 可用。",
                gpu=gpu_bit,
                backend="本地 Diffusers",
                next_step="可返回生成；缺权重时到下方确认 LoRA/基座。",
            )
        if "huggingface" in backend_id or "cloud" in backend_id:
            return _summary_html(
                lead="将使用 Hugging Face。",
                gpu=gpu_bit,
                backend="Hugging Face",
                next_step="也可继续配置本地 Diffusers 模型资产。",
            )
        return _summary_html(
            lead=f"推荐后端：{backend_id}。",
            gpu=gpu_bit,
            backend=str(backend_id),
            next_step="按下方说明书完成配置后再次检测。",
        )

    if decision is not None and getattr(decision, "needs_setup", False):
        return _summary_html(
            lead="还需配置本地环境。",
            gpu=gpu_bit,
            backend="未就绪",
            next_step="安装 PyTorch（CUDA/ROCm）→ 确认 Diffusers 资产 → 再检测。",
        )

    if report.recommendation and report.recommendation.backend_id == "local_diffusers":
        return _summary_html(
            lead="建议优先本地 Diffusers。",
            gpu=gpu_bit,
            backend="本地 Diffusers（建议）",
            next_step="确认 checkpoint / LoRA 后点「重新检测」。",
        )

    return _summary_html(
        lead="检测完成。",
        gpu=gpu_bit,
        backend="待确认",
        next_step="按下方说明书安装后再次检测。",
    )


def status_pill_variant(
    decision: Any | None = None,
    report: HardwareReport | None = None,
    *,
    detected: bool = False,
    demo_only: bool = False,
    mock_force: bool = False,
) -> str:
    """顶栏状态徽标样式：success / warning / neutral / brand。"""
    if demo_only:
        return "neutral"
    if mock_force and detected:
        return "brand"
    if not detected:
        return "neutral"
    if decision is not None and getattr(decision, "backend", None) is not None:
        backend_id = decision.backend.backend_id
        if backend_id == "local_diffusers":
            return "success"
        if "huggingface" in backend_id or "cloud" in backend_id:
            return "success"
        return "brand"
    if decision is not None and getattr(decision, "needs_setup", True):
        return "warning"
    if report is not None and report.recommendation:
        if report.recommendation.backend_id == "local_diffusers":
            return "success"
        if report.recommendation.backend_id == "cpu_tools":
            return "warning"
    return "warning"


def status_pill_for(
    decision: Any | None = None,
    report: HardwareReport | None = None,
    *,
    detected: bool = False,
    demo_only: bool = False,
    mock_force: bool = False,
) -> str:
    """顶栏短状态文案（单行，不含 HTML）。"""
    if demo_only:
        return "本地环境 · CPU 配置/演示模式"
    if mock_force and detected:
        return "本地环境 · 强制 mock"
    if not detected:
        return "本地环境 · 尚未检测"
    if decision is not None and getattr(decision, "backend", None) is not None:
        backend_id = decision.backend.backend_id
        if backend_id == "local_diffusers":
            return "本地环境 · Diffusers 就绪"
        if "huggingface" in backend_id or "cloud" in backend_id:
            return "本地环境 · Hugging Face 可用"
        return f"本地环境 · 将使用 {backend_id}"
    if decision is not None and getattr(decision, "needs_setup", True):
        return "本地环境 · 需要配置"
    if report is not None and report.recommendation:
        if report.recommendation.backend_id == "local_diffusers":
            return "本地环境 · Diffusers 就绪"
        if report.recommendation.backend_id == "cpu_tools":
            return "本地环境 · 需要配置"
    return "本地环境 · 需要配置"


def format_status_pill(
    decision: Any | None = None,
    report: HardwareReport | None = None,
    *,
    detected: bool = False,
    demo_only: bool = False,
    mock_force: bool = False,
) -> str:
    """顶栏 gr.HTML 用的状态徽标（警告用浅橙，避免与品牌粉混淆）。"""
    text = status_pill_for(
        decision,
        report,
        detected=detected,
        demo_only=demo_only,
        mock_force=mock_force,
    )
    variant = status_pill_variant(
        decision,
        report,
        detected=detected,
        demo_only=demo_only,
        mock_force=mock_force,
    )
    safe = escape(text)
    return (
        f'<div class="dorofill-status-pill-inner dorofill-status-{variant}" '
        f'title="{safe}">{safe}</div>'
    )


def format_detect_status(*, phase: str, elapsed_s: int | None = None) -> str:
    """环境检测区旁的中文状态补充（不改 Gradio 原生进度 DOM）。"""
    if phase == "running":
        elapsed = f'<span class="dorofill-detect-elapsed">已用时 {elapsed_s or 0} 秒</span>'
        return (
            '<div class="dorofill-detect-status dorofill-detect-running">'
            '<span class="dorofill-detect-icon" aria-hidden="true">◎</span>'
            '<div class="dorofill-detect-copy">'
            "<strong>正在检测运行环境……</strong>"
            f"{elapsed}</div></div>"
        )
    if phase == "done":
        elapsed = (
            f'<span class="dorofill-detect-elapsed">已用时 {elapsed_s} 秒</span>'
            if elapsed_s is not None
            else ""
        )
        return (
            '<div class="dorofill-detect-status dorofill-detect-done">'
            '<span class="dorofill-detect-icon" aria-hidden="true">✓</span>'
            '<div class="dorofill-detect-copy">'
            "<strong>检测完成</strong>"
            f"{elapsed}</div></div>"
        )
    return (
        '<div class="dorofill-detect-status dorofill-detect-idle">'
        '<span class="dorofill-detect-icon" aria-hidden="true">○</span>'
        '<div class="dorofill-detect-copy">'
        "<strong>等待检测</strong>"
        "<span class=\"dorofill-detect-elapsed\">打开设置或点「重新检测」</span>"
        "</div></div>"
    )
