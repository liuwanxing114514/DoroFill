"""Fault-isolated Windows fact collection; no probe is a readiness claim."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from dorofill.hardware.models import GPUFact, OSFact, RuntimeFact

Runner = Callable[..., subprocess.CompletedProcess[str]]


def classify_windows(name: str, build: int | None, architecture: str) -> OSFact:
    arch = architecture.lower()
    if "arm" in arch:
        return OSFact(name, str(build or ""), build, architecture, "limited", "ARM64 不承诺 GPU 推理")
    if not name.lower().startswith("windows"):
        return OSFact(name, str(build or ""), build, architecture, "out_of_scope", "本分支只支持 Windows")
    if build is None:
        return OSFact(name, "unknown", None, architecture, "unverified", "无法读取 Windows build")
    if build >= 22631:
        return OSFact(name, str(build), build, architecture, "supported", "Windows 11 23H2/24H2 x64 正式平台")
    if build >= 19045:
        return OSFact(name, str(build), build, architecture, "compatible", "Windows 10 22H2 兼容支持；微软常规支持已结束")
    if build >= 10240:
        return OSFact(name, str(build), build, architecture, "cpu_only", "旧版 Windows 10：仅 CPU 工具；GPU 推理未验证")
    return OSFact(name, str(build), build, architecture, "unsupported", "Windows 7/8 不支持")


def collect_os() -> OSFact:
    name = platform.system() or "unknown"
    version = platform.version()
    build = None
    if name == "Windows":
        try:
            build = int(platform.win32_ver()[1].split(".")[-1])
        except (ValueError, IndexError):
            try:
                build = int(version.split(".")[-1])
            except (ValueError, IndexError):
                pass
    fact = classify_windows(name, build, platform.machine() or "unknown")
    return OSFact(fact.name, version, fact.build, fact.architecture, fact.support_level, fact.reason)


def _vendor(name: str, pnp: str = "") -> str:
    text = (name + " " + pnp).lower()
    if "nvidia" in text or "ven_10de" in text:
        return "nvidia"
    if "amd" in text or "radeon" in text or "ven_1002" in text:
        return "amd"
    if "intel" in text or "ven_8086" in text:
        return "intel"
    return "unknown"


def collect_gpus(*, runner: Runner = subprocess.run) -> tuple[list[GPUFact], list[dict[str, str]]]:
    if os.name != "nt":
        return [], [{"code": "GPU_PROBE_NON_WINDOWS", "message": "GPU WMI 探测仅在 Windows 执行"}]
    # Win32_VideoController.AdapterRAM is a 32-bit field and truncates modern
    # VRAM. Prefer the display-class driver's uint64 qwMemorySize; when absent,
    # report unknown rather than mistaking shared/truncated memory for VRAM.
    script = (
        "$m=@{}; Get-ChildItem 'HKLM:\\SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\*' -ErrorAction SilentlyContinue | % {"
        "$p=Get-ItemProperty $_.PSPath; if($p.DriverDesc -and $p.'HardwareInformation.qwMemorySize'){$m[$p.DriverDesc]=[uint64]$p.'HardwareInformation.qwMemorySize'}}; "
        "Get-CimInstance Win32_VideoController | % {[pscustomobject]@{PNPDeviceID=$_.PNPDeviceID;Name=$_.Name;DriverVersion=$_.DriverVersion;"
        "DedicatedMemory=$m[$_.Name];AdapterCompatibility=$_.AdapterCompatibility}} | ConvertTo-Json -Compress"
    )
    try:
        cp = runner(["powershell.exe", "-NoProfile", "-Command", script], capture_output=True, text=True, timeout=8, check=False)
        if cp.returncode:
            raise RuntimeError(f"exit={cp.returncode}")
        raw = json.loads(cp.stdout or "[]")
        rows = raw if isinstance(raw, list) else [raw]
        facts = []
        for index, row in enumerate(rows):
            name = str(row.get("Name") or "Unknown adapter")
            pnp = str(row.get("PNPDeviceID") or "")
            lower = (name + " " + str(row.get("AdapterCompatibility") or "")).lower()
            virtual = any(x in lower for x in ("virtual", "remote", "basic display", "parsec", "vmware", "hyper-v", "indirect display", "idd", "oray", "raylink"))
            ram = row.get("DedicatedMemory")
            dedicated = int(ram) // (1024 * 1024) if isinstance(ram, (int, float)) and ram > 0 else None
            vendor = _vendor(name, pnp)
            amd_integrated = vendor == "amd" and "radeon(tm) graphics" in lower
            discrete = not virtual and not amd_integrated and (vendor in {"nvidia", "amd"} or (vendor == "intel" and "arc" in lower))
            facts.append(GPUFact(f"gpu-{index}", vendor, name, str(row.get("DriverVersion") or "") or None, dedicated, None, discrete, virtual))
        return facts, []
    except Exception as exc:  # noqa: BLE001
        return [], [{"code": "GPU_WMI_FAILED", "message": f"显卡 WMI 探测失败：{type(exc).__name__}"}]


def collect_memory() -> tuple[int | None, int | None]:
    if os.name != "nt":
        return None, None
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong), ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong), ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong), ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong), ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        state = MEMORYSTATUSEX()
        state.dwLength = ctypes.sizeof(state)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            raise OSError("GlobalMemoryStatusEx failed")
        return state.ullTotalPhys // 1048576, state.ullAvailPhys // 1048576
    except Exception:  # noqa: BLE001
        return None, None


def collect_torch_runtimes() -> list[RuntimeFact]:
    facts: list[RuntimeFact] = []
    try:
        import torch  # type: ignore[import-not-found]
        version = str(torch.__version__)
        hip = getattr(torch.version, "hip", None)
        cuda_version = getattr(torch.version, "cuda", None)
        cuda_ok = bool(torch.cuda.is_available())
        name = None
        allocation_ok = False
        if cuda_ok:
            name = str(torch.cuda.get_device_name(0))
            try:
                tensor = torch.empty((1,), device="cuda")
                allocation_ok = tensor.device.type == "cuda"
                del tensor
            except Exception:
                allocation_ok = False
        rid = "rocm" if hip else "cuda"
        facts.append(RuntimeFact(rid, cuda_ok and allocation_ok, str(hip or cuda_version or version), (name,) if name else (), "PyTorch 小张量分配通过" if allocation_ok else "PyTorch runtime 未就绪", None if allocation_ok else f"{rid.upper()}_ALLOC_FAILED"))
        xpu = getattr(torch, "xpu", None)
        xpu_ok = bool(xpu and xpu.is_available())
        xpu_alloc = False
        xpu_name = None
        if xpu_ok:
            try:
                xpu_name = str(xpu.get_device_name(0))
                tensor = torch.empty((1,), device="xpu")
                xpu_alloc = tensor.device.type == "xpu"
                del tensor
            except Exception:
                xpu_alloc = False
        facts.append(RuntimeFact("xpu", xpu_ok and xpu_alloc, version, (xpu_name,) if xpu_name else (), "PyTorch XPU 小张量分配通过" if xpu_alloc else "Intel XPU runtime 未就绪", None if xpu_alloc else "XPU_ALLOC_FAILED"))
    except Exception as exc:  # noqa: BLE001
        detail = f"PyTorch 不可用：{type(exc).__name__}"
        facts.extend([RuntimeFact("cuda", False, detail=detail, error_code="TORCH_UNAVAILABLE"), RuntimeFact("rocm", False, detail=detail, error_code="TORCH_UNAVAILABLE"), RuntimeFact("xpu", False, detail=detail, error_code="TORCH_UNAVAILABLE")])
    return facts


def collect_vulkan(*, runner: Runner = subprocess.run) -> RuntimeFact:
    tool = shutil.which("vulkaninfo")
    if not tool:
        return RuntimeFact("vulkan", False, detail="未找到 Vulkan loader 工具 vulkaninfo", error_code="VULKAN_LOADER_MISSING")
    try:
        cp = runner([tool, "--summary"], capture_output=True, text=True, timeout=8, check=False)
        if cp.returncode:
            return RuntimeFact("vulkan", False, detail=f"vulkaninfo exit={cp.returncode}", error_code="VULKAN_PREFLIGHT_FAILED")
        devices = tuple(line.split("=", 1)[1].strip() for line in cp.stdout.splitlines() if "deviceName" in line and "=" in line)
        if not devices:
            return RuntimeFact("vulkan", False, detail="Vulkan loader 可用但没有设备", error_code="VULKAN_NO_DEVICE")
        api = next((line.split("=", 1)[1].strip() for line in cp.stdout.splitlines() if "Vulkan Instance Version" in line and "=" in line), None)
        return RuntimeFact("vulkan", True, api, devices, "仅完成枚举，未加载 SDXL")
    except subprocess.TimeoutExpired:
        return RuntimeFact("vulkan", False, detail="Vulkan 探测超时", error_code="VULKAN_TIMEOUT")
    except Exception as exc:  # noqa: BLE001
        return RuntimeFact("vulkan", False, detail=f"Vulkan 探测失败：{type(exc).__name__}", error_code="VULKAN_PREFLIGHT_FAILED")


def disk_free(path: Path) -> int | None:
    try:
        target = path if path.exists() else path.parent
        return int(shutil.disk_usage(target).free)
    except Exception:  # noqa: BLE001
        return None
