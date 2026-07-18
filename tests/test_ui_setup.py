from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from dorofill.hardware.models import GPUFact, HardwareReport, OSFact, Recommendation
from dorofill.ui_setup import (
    OFFICIAL_DOWNLOADS,
    SETUP_GUIDE_FILES,
    action_buttons_for_report,
    format_status_pill,
    resolve_setup_guide,
    resolve_setup_guides_dir,
    status_pill_for,
    summary_for_report,
)


def _report(gpus: list[GPUFact], *, recommendation: Recommendation | None = None) -> HardwareReport:
    return HardwareReport(
        schema_version="1.0",
        app_version="test",
        os=OSFact("Windows", "11", 26100, "AMD64", "supported", "test"),
        install_writable=True,
        memory_total_mb=16384,
        memory_available_mb=8192,
        model_disk_free_bytes=100_000_000_000,
        gpus=gpus,
        recommendation=recommendation,
    )


@dataclass
class _Backend:
    backend_id: str


@dataclass
class _Decision:
    backend: _Backend | None
    reason: str = ""
    setup_steps: tuple[str, ...] = ()

    @property
    def needs_setup(self) -> bool:
        return self.backend is None


@pytest.mark.parametrize(
    "gpus,enabled_keys",
    [
        ([], {"huggingface"}),
        (
            [GPUFact("n", "nvidia", "RTX Test", dedicated_vram_mb=12288, discrete=True)],
            {"pytorch_cuda", "vulkan", "huggingface"},
        ),
        (
            [GPUFact("a", "amd", "Radeon Test", dedicated_vram_mb=8192, discrete=True)],
            {"rocm", "vulkan", "huggingface"},
        ),
        (
            [GPUFact("v", "nvidia", "Virtual Display", dedicated_vram_mb=65536, virtual=True)],
            {"huggingface"},
        ),
        (
            [
                GPUFact("n", "nvidia", "RTX", dedicated_vram_mb=12288, discrete=True),
                GPUFact("a", "amd", "Radeon", dedicated_vram_mb=8192, discrete=True),
            ],
            {"pytorch_cuda", "rocm", "vulkan", "huggingface"},
        ),
    ],
)
def test_action_buttons_enable_by_hardware(
    gpus: list[GPUFact], enabled_keys: set[str]
) -> None:
    actions = action_buttons_for_report(_report(gpus))
    assert {a.key for a in actions if a.enabled} == enabled_keys
    assert all(a.guide_id in SETUP_GUIDE_FILES for a in actions)
    assert "comfyui" not in SETUP_GUIDE_FILES
    assert all(a.key != "comfyui" for a in actions)
    assert actions[0].key == "pytorch_cuda"
    assert actions[-1].key == "huggingface" and actions[-1].enabled


def test_action_buttons_without_report_only_huggingface() -> None:
    actions = action_buttons_for_report(None)
    assert {a.key for a in actions if a.enabled} == {"huggingface"}
    assert all(a.key != "comfyui" for a in actions)


def test_setup_guides_exist_with_official_download_links() -> None:
    root = resolve_setup_guides_dir()
    assert root is not None
    assert set(SETUP_GUIDE_FILES) == {
        "pytorch_cuda",
        "rocm",
        "vulkan",
        "huggingface",
    }
    for guide_id, filename in SETUP_GUIDE_FILES.items():
        path = resolve_setup_guide(guide_id)
        assert path is not None and path == root / filename
        text = path.read_text(encoding="utf-8")
        assert "说明书" in text or "配置" in text
        assert "http" in text
        if guide_id == "pytorch_cuda":
            assert OFFICIAL_DOWNLOADS["nvidia_driver"] in text
            assert OFFICIAL_DOWNLOADS["pytorch_locally"] in text
        if guide_id == "rocm":
            assert OFFICIAL_DOWNLOADS["rocm_windows"] in text
        if guide_id == "huggingface":
            assert OFFICIAL_DOWNLOADS["huggingface_tokens"] in text
    assert (root / "_style.css").is_file()
    assert resolve_setup_guide("comfyui") is None


def test_status_pill_short_cases() -> None:
    assert status_pill_for(detected=False) == "本地环境 · 尚未检测"
    assert status_pill_for(demo_only=True) == "本地环境 · CPU 配置/演示模式"
    assert (
        status_pill_for(_Decision(_Backend("local_diffusers")), detected=True)
        == "本地环境 · Diffusers 就绪"
    )
    assert (
        status_pill_for(_Decision(None), detected=True) == "本地环境 · 需要配置"
    )
    html = format_status_pill(
        _Decision(_Backend("local_diffusers")), detected=True
    )
    assert "Diffusers 就绪" in html
    assert "Comfy" not in html
    assert "dorofill-status-pill-inner" in html
    assert "dorofill-status-success" in html
    warn = format_status_pill(_Decision(None), detected=True)
    assert "dorofill-status-warning" in warn
    assert "\n" not in status_pill_for(_Decision(None), detected=True)


def test_summary_for_report_compact() -> None:
    undet = summary_for_report(None, detected=False)
    assert "尚未检测" in undet
    assert "重新检测" in undet
    assert "dorofill-setup-summary" in undet

    ready = summary_for_report(
        _report(
            [GPUFact("n", "nvidia", "RTX Test", discrete=True)],
            recommendation=Recommendation("local_diffusers", None, "ok"),
        ),
        _Decision(_Backend("local_diffusers")),
        detected=True,
    )
    assert "Diffusers" in ready
    assert "Comfy" not in ready
    assert "RTX Test" in ready
    assert "显卡" in ready
    assert "当前后端" in ready

    diffusers = summary_for_report(
        _report([GPUFact("a", "amd", "RX Test", discrete=True)]),
        _Decision(_Backend("local_diffusers")),
        detected=True,
    )
    assert "本地 Diffusers" in diffusers
    assert "RX Test" in diffusers

    needs = summary_for_report(
        _report([GPUFact("n", "nvidia", "RTX Test", discrete=True)]),
        _Decision(None),
        detected=True,
    )
    assert "Diffusers" in needs or "PyTorch" in needs
    assert "Comfy" not in needs
    assert "LoRA" in needs or "下一步" in needs


def test_format_detect_status_phases() -> None:
    from dorofill.ui_setup import format_detect_status

    idle = format_detect_status(phase="idle")
    assert "等待检测" in idle
    running = format_detect_status(phase="running", elapsed_s=0)
    assert "正在检测运行环境" in running
    done = format_detect_status(phase="done", elapsed_s=3)
    assert "检测完成" in done
    assert "已用时 3 秒" in done


def test_guide_paths_are_under_docs_or_resources() -> None:
    root = resolve_setup_guides_dir()
    assert root is not None
    assert root.name == "setup-guides"
    assert any(part in {"docs", "resources", "_resources"} for part in Path(root).parts)
