"""Pure backend candidate evaluation and explainable recommendation."""

from __future__ import annotations

from dorofill.hardware.models import BackendCandidate, BackendStatus, GPUFact, Recommendation, RuntimeFact

PRIORITY = {
    "local_diffusers": 0,
    "local_cuda": 1,
    "local_xpu": 2,
    "local_rocm": 3,
    "local_sdcpp_vulkan": 4,
    "cpu_tools": 5,
    "byok_huggingface": 6,
}
STATUS_RANK = {
    BackendStatus.READY: 0,
    BackendStatus.AVAILABLE_UNVERIFIED: 1,
    BackendStatus.EXPERIMENTAL: 2,
    BackendStatus.SETUP_REQUIRED: 3,
    BackendStatus.UNSUPPORTED: 4,
    BackendStatus.FAILED: 5,
}


def evaluate_candidates(
    *,
    gpus: list[GPUFact],
    runtimes: list[RuntimeFact],
    local_diffusers_ready: bool,
    local_diffusers_reason: str,
    assets_ready: bool,
    cloud_supported: bool,
    os_support: str,
    compatibility: dict,
    last_success: str | None = None,
) -> tuple[list[BackendCandidate], Recommendation]:
    runtime = {r.runtime_id: r for r in runtimes}
    candidates: list[BackendCandidate] = []
    candidates.append(
        BackendCandidate(
            "local_diffusers",
            None,
            BackendStatus.READY if local_diffusers_ready else BackendStatus.SETUP_REQUIRED,
            "supported" if local_diffusers_ready else "unverified",
            (local_diffusers_reason,),
            (
                "配置 Diffusers checkpoint/config_dir，并确保角色 LoRA 文件存在",
            )
            if not local_diffusers_ready
            else (),
            manual_attempt_allowed=True,
            validated=local_diffusers_ready,
        )
    )
    mapping = (
        ("local_cuda", "nvidia", "cuda"),
        ("local_xpu", "intel", "xpu"),
        ("local_rocm", "amd", "rocm"),
    )
    for backend, vendor, rid in mapping:
        devices = [g for g in gpus if g.vendor == vendor and not g.virtual]
        if backend == "local_xpu":
            devices = [g for g in devices if "arc" in g.name.lower()]
        if not devices:
            candidates.append(
                BackendCandidate(
                    backend,
                    None,
                    BackendStatus.UNSUPPORTED,
                    "unverified",
                    (f"未检测到匹配的 {vendor} 设备",),
                    error_code=f"{rid.upper()}_DEVICE_MISSING",
                )
            )
            continue
        for gpu in devices:
            rt = runtime.get(rid)
            if os_support in {"unsupported", "cpu_only", "out_of_scope"}:
                status, reason, code = (
                    BackendStatus.UNSUPPORTED,
                    "当前 Windows/架构不支持本地 GPU 推理",
                    "OS_GPU_UNSUPPORTED",
                )
            elif not rt or not rt.available:
                status, reason, code = (
                    BackendStatus.SETUP_REQUIRED,
                    (rt.detail if rt else f"{rid} runtime 未发现"),
                    (rt.error_code if rt else f"{rid.upper()}_RUNTIME_MISSING"),
                )
            elif not assets_ready:
                status, reason, code = (
                    BackendStatus.SETUP_REQUIRED,
                    "runtime 小张量测试通过，但 checkpoint/LoRA 未就绪",
                    "ASSETS_NOT_READY",
                )
            else:
                key = f"{gpu.name}|{backend}".lower()
                verified = bool(compatibility.get(key, False))
                status = (
                    BackendStatus.READY
                    if verified
                    else BackendStatus.AVAILABLE_UNVERIFIED
                )
                reason = (
                    "项目记录已验证且 runtime 小张量测试通过"
                    if verified
                    else "runtime 小张量测试通过；该硬件组合待实体机验证"
                )
                code = None
            limitations = (
                ("Windows 下并非所有 AMD 卡都支持当前 ROCm/HIP 组合",)
                if backend == "local_rocm"
                else ()
            )
            candidates.append(
                BackendCandidate(
                    backend,
                    gpu.device_id,
                    status,
                    "verified" if status is BackendStatus.READY else "unverified",
                    (reason,),
                    (f"安装/修复 {rid} PyTorch runtime",)
                    if status is BackendStatus.SETUP_REQUIRED
                    else (),
                    limitations,
                    code,
                    status
                    in {BackendStatus.AVAILABLE_UNVERIFIED, BackendStatus.READY},
                    gpu.dedicated_vram_mb,
                    status is BackendStatus.READY,
                )
            )
    vk = runtime.get("vulkan")
    if vk and vk.available:
        for gpu in [g for g in gpus if not g.virtual] or [None]:
            candidates.append(
                BackendCandidate(
                    "local_sdcpp_vulkan",
                    gpu.device_id if gpu else None,
                    BackendStatus.EXPERIMENTAL,
                    "experimental",
                    ("Vulkan 设备已枚举；不等同 SDXL 可用",),
                    (
                        "从固定 commit 在独立环境构建 stable-diffusion.cpp",
                        "用户主动点击测试本地生成",
                    ),
                    ("首版保持 experimental/available_unverified",),
                    None,
                    True,
                    gpu.dedicated_vram_mb if gpu else None,
                )
            )
    else:
        candidates.append(
            BackendCandidate(
                "local_sdcpp_vulkan",
                None,
                BackendStatus.SETUP_REQUIRED,
                "experimental",
                ((vk.detail if vk else "Vulkan 未探测"),),
                ("安装 Vulkan loader/驱动后重新检测",),
                ("Vulkan 枚举成功也不代表 SDXL 可用",),
                vk.error_code if vk else "VULKAN_UNKNOWN",
                False,
            )
        )
    candidates.append(
        BackendCandidate(
            "cpu_tools",
            None,
            BackendStatus.READY,
            "supported",
            ("Prompt、样图、加字及 PNG/GIF/ZIP 可用；不运行 SDXL",),
            limitations=("不得自动运行 SDXL",),
            validated=True,
        )
    )
    candidates.append(
        BackendCandidate(
            "byok_huggingface",
            None,
            BackendStatus.READY if cloud_supported else BackendStatus.UNSUPPORTED,
            "character_declared" if cloud_supported else "unsupported",
            (
                "角色已声明云端 LoRA 映射"
                if cloud_supported
                else "角色缺少云端 LoRA 映射，不退化为普通生成"
            ),
            error_code=None if cloud_supported else "BYOK_CHARACTER_LORA_MISSING",
        )
    )
    usable = [
        c
        for c in candidates
        if c.status
        in {
            BackendStatus.READY,
            BackendStatus.AVAILABLE_UNVERIFIED,
            BackendStatus.EXPERIMENTAL,
        }
    ]

    def score(c: BackendCandidate) -> tuple[int, int, int]:
        last = -1 if last_success and c.backend_id == last_success else 0
        return (
            PRIORITY.get(c.backend_id, 99) * 10 + STATUS_RANK[c.status] + last,
            -(c.dedicated_vram_mb or 0),
            0,
        )

    selected = min(usable, key=score)
    risks = selected.limitations + (
        () if selected.status is BackendStatus.READY else ("该组合不是正式硬件支持声明",)
    )
    return candidates, Recommendation(
        selected.backend_id, selected.device_id, "；".join(selected.reasons), risks
    )
