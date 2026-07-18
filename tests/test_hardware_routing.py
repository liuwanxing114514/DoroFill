from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from dorofill.hardware.diagnostics import diagnostic_json
from dorofill.hardware.models import BackendStatus, GPUFact, HardwareReport, OSFact, RuntimeFact
from dorofill.hardware.preflight import evaluate_candidates
from dorofill.hardware.probe import classify_windows, collect_gpus, collect_vulkan
from dorofill.hardware.sdcpp import SdCppRequest, build_sd_cli_command


@pytest.mark.parametrize(
    "name,build,arch,level",
    [
        ("Windows", 26100, "AMD64", "supported"),
        ("Windows", 22631, "AMD64", "supported"),
        ("Windows", 19045, "AMD64", "compatible"),
        ("Windows", 19044, "AMD64", "cpu_only"),
        ("Windows", 7601, "AMD64", "unsupported"),
        ("Windows", 26100, "ARM64", "limited"),
        ("Linux", 1, "x86_64", "out_of_scope"),
    ],
)
def test_windows_support_matrix(name: str, build: int, arch: str, level: str) -> None:
    assert classify_windows(name, build, arch).support_level == level


def _runtime(runtime_id: str, available: bool = True, code: str | None = None) -> RuntimeFact:
    return RuntimeFact(runtime_id, available, error_code=code, detail="test")


def _evaluate(gpus: list[GPUFact], runtimes: list[RuntimeFact], **kwargs):
    return evaluate_candidates(
        gpus=gpus,
        runtimes=runtimes,
        local_diffusers_ready=kwargs.get("local_diffusers_ready", False),
        local_diffusers_reason=kwargs.get("local_diffusers_reason", "test"),
        assets_ready=kwargs.get("assets_ready", True),
        cloud_supported=kwargs.get("cloud_supported", False),
        os_support="supported",
        compatibility=kwargs.get("compatibility", {}),
        last_success=kwargs.get("last_success"),
    )


@pytest.mark.parametrize(
    "gpu,runtime,backend,status",
    [
        (GPUFact("n", "nvidia", "RTX Test", dedicated_vram_mb=12288, discrete=True), _runtime("cuda"), "local_cuda", BackendStatus.AVAILABLE_UNVERIFIED),
        (GPUFact("a", "amd", "Old Radeon", dedicated_vram_mb=8192, discrete=True), _runtime("rocm", False, "ROCM_ALLOC_FAILED"), "local_rocm", BackendStatus.SETUP_REQUIRED),
        (GPUFact("i", "intel", "Intel Arc A770", dedicated_vram_mb=16384, discrete=True), _runtime("xpu"), "local_xpu", BackendStatus.AVAILABLE_UNVERIFIED),
        (GPUFact("ig", "intel", "Intel UHD", shared_memory_mb=24576), _runtime("xpu"), "local_xpu", BackendStatus.UNSUPPORTED),
    ],
)
def test_backend_matrix(gpu: GPUFact, runtime: RuntimeFact, backend: str, status: BackendStatus) -> None:
    candidates, _ = _evaluate([gpu], [runtime, _runtime("vulkan", False)])
    assert next(c for c in candidates if c.backend_id == backend).status is status


def test_local_diffusers_ready_wins_without_local_runtime() -> None:
    _, rec = _evaluate(
        [],
        [_runtime("vulkan", False)],
        local_diffusers_ready=True,
        local_diffusers_reason="paths ok",
    )
    assert rec.backend_id == "local_diffusers"


def test_intel_arc_xpu_precedes_vulkan_and_vulkan_is_experimental() -> None:
    gpu = GPUFact("arc", "intel", "Intel Arc A770", dedicated_vram_mb=16384, discrete=True)
    candidates, rec = _evaluate([gpu], [_runtime("xpu"), RuntimeFact("vulkan", True, devices=("Arc",))])
    assert rec.backend_id == "local_xpu"
    assert next(c for c in candidates if c.backend_id == "local_sdcpp_vulkan").status is BackendStatus.EXPERIMENTAL


def test_virtual_gpu_is_never_recommended_and_shared_memory_not_sorted_as_vram() -> None:
    virtual = GPUFact("v", "nvidia", "Virtual Display", dedicated_vram_mb=65536, virtual=True)
    integrated = GPUFact("i", "intel", "Intel UHD", shared_memory_mb=65536)
    _, rec = _evaluate([virtual, integrated], [_runtime("cuda"), _runtime("xpu"), _runtime("vulkan", False)])
    assert rec.backend_id == "cpu_tools"


def test_last_success_only_weights_a_still_usable_backend() -> None:
    gpu = GPUFact("n", "nvidia", "RTX Test", dedicated_vram_mb=12288, discrete=True)
    _, rec = _evaluate([gpu], [_runtime("cuda"), _runtime("vulkan", False)], last_success="local_rocm")
    assert rec.backend_id == "local_cuda"


def test_all_generation_unavailable_falls_back_to_cpu_and_doro_cloud_is_not_used() -> None:
    candidates, rec = _evaluate([], [_runtime("vulkan", False)], cloud_supported=False)
    assert rec.backend_id == "cpu_tools"
    assert next(c for c in candidates if c.backend_id == "byok_huggingface").error_code == "BYOK_CHARACTER_LORA_MISSING"


@pytest.mark.parametrize(
    "stdout,returncode,error",
    [("", 0, "VULKAN_NO_DEVICE"), ("", 1, "VULKAN_PREFLIGHT_FAILED"), ("deviceName = AMD Radeon\n", 0, None), ("deviceName = Intel Arc\n", 0, None)],
)
def test_vulkan_preflight(monkeypatch: pytest.MonkeyPatch, stdout: str, returncode: int, error: str | None) -> None:
    monkeypatch.setattr("dorofill.hardware.probe.shutil.which", lambda _: "vulkaninfo.exe")
    def runner(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], returncode, stdout=stdout, stderr="")
    fact = collect_vulkan(runner=runner)
    assert fact.error_code == error


def test_vulkan_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("dorofill.hardware.probe.shutil.which", lambda _: "vulkaninfo.exe")
    def runner(*args, **kwargs):
        raise subprocess.TimeoutExpired("vulkaninfo", 8)
    assert collect_vulkan(runner=runner).error_code == "VULKAN_TIMEOUT"


def test_wmi_failure_is_isolated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("dorofill.hardware.probe.os.name", "nt")
    def runner(*args, **kwargs):
        raise OSError("WMI unavailable")
    gpus, errors = collect_gpus(runner=runner)
    assert gpus == [] and errors[0]["code"] == "GPU_WMI_FAILED"


def test_wmi_keeps_virtual_and_integrated_devices_but_marks_them_non_discrete(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("dorofill.hardware.probe.os.name", "nt")
    rows = '[{"Name":"OrayIddDriver Device","PNPDeviceID":"x","DedicatedMemory":null},{"Name":"AMD Radeon(TM) Graphics","PNPDeviceID":"VEN_1002","DedicatedMemory":536870912}]'
    def runner(*args, **kwargs):
        return subprocess.CompletedProcess(args[0], 0, stdout=rows, stderr="")
    gpus, errors = collect_gpus(runner=runner)
    assert errors == []
    assert gpus[0].virtual is True and gpus[0].discrete is False
    assert gpus[1].virtual is False and gpus[1].discrete is False


def test_diagnostic_report_redacts_secrets_paths_and_tracking_fields() -> None:
    report = HardwareReport("1", "0.6.5", OSFact("Windows", "10", 26100, "AMD64", "supported", "ok"), True, 1, 1, 1, last_test={"api_key": "secret", "prompt": "private", "path": r"C:\\Users\\Alice\\thing.log", "mac": "aa"})
    text = diagnostic_json(report)
    assert "secret" not in text and "private" not in text and "Alice" not in text and "aa" not in text
    parsed = json.loads(text)
    assert parsed["schema_version"] == "1"
    assert "candidates" not in parsed


def test_sdcpp_command_is_argument_array_and_preserves_chinese_space_paths(tmp_path: Path) -> None:
    req = SdCppRequest(tmp_path / "工具 目录" / "sd-cli.exe", tmp_path / "模型 中文.safetensors", tmp_path / "LoRA 中文", tmp_path / "输出 图.png", "drx_doro, 开心", "bad", 42)
    command = build_sd_cli_command(req)
    assert isinstance(command, list)
    assert str(req.checkpoint) in command and str(req.output) in command
    assert "shell" not in " ".join(command).lower()


def test_pinned_sdcpp_and_chinese_installer_metadata() -> None:
    repo = Path(__file__).resolve().parents[1]
    runtime = json.loads((repo / "config" / "sdcpp_runtime.json").read_text(encoding="utf-8"))
    assert len(runtime["commit"]) == 40
    assert runtime["binary"]["distribution"] == "build_from_source"
    installer = (repo / "installer" / "DoroFill.iss").read_text(encoding="utf-8")
    assert "ChineseSimplified.isl" in installer and "ShowLanguageDialog=no" in installer
    assert "AppMutex=Local\\DoroFill.Application.6" in installer
    assert "TerminateDoroFillProcesses" in installer
    launcher = (repo / "src" / "dorofill" / "windows_launcher.py").read_text(encoding="utf-8")
    assert "DoroFill.Application.6" in launcher
