#!/usr/bin/env python3
"""M2.1b-gate: minimal BF16 Diffusers inference gate (offline, deletable).

Independent / deletable. Does NOT touch GenerationService, Router, UI, or ComfyUI.
Fixed dtype=bfloat16 only (no float16/float32 fallback).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# Strict offline before importing hub-using stacks that may auto-fetch.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DIFFUSERS_OFFLINE"] = "1"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


DEFAULT_CHECKPOINT = Path(
    r"D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors"
    r"\animagine-xl-4.0.safetensors"
)
DEFAULT_CONFIG_DIR = Path(
    r"D:\app\models\diffusers-configs\stable-diffusion-xl-base-1.0@46216598"
)

# Smoke params: valid for SDXL, low cost (not quality acceptance).
SMOKE_PARAMS = {
    "prompt": (
        "1girl, solo, anime style, simple background, looking at viewer, "
        "masterpiece, best quality"
    ),
    "negative_prompt": (
        "lowres, bad anatomy, bad hands, text, error, missing fingers, "
        "extra digit, fewer digits, cropped, worst quality, low quality"
    ),
    "seeds": (42, 43),
    "width": 768,
    "height": 768,
    "steps": 8,
    "guidance_scale": 5.0,
    "dtype": "bfloat16",
}

SDXL_CONFIG_REQUIRED_RELATIVE = (
    "model_index.json",
    "scheduler/scheduler_config.json",
    "tokenizer/tokenizer_config.json",
    "tokenizer/vocab.json",
    "tokenizer/merges.txt",
    "tokenizer_2/tokenizer_config.json",
    "tokenizer_2/vocab.json",
    "tokenizer_2/merges.txt",
    "text_encoder/config.json",
    "text_encoder_2/config.json",
    "unet/config.json",
    "vae/config.json",
)

DEFAULT_CONFIG_REPO_ID = "stabilityai/stable-diffusion-xl-base-1.0"
MILESTONE = "M2.1b-gate"


@dataclass
class AttemptRecord:
    dtype: str
    ok: bool
    error: str | None = None
    load_seconds: float | None = None
    infer1_seconds: float | None = None
    infer2_seconds: float | None = None
    seed1: int | None = None
    seed2: int | None = None
    pipe_id_first: str | None = None
    pipe_id_second: str | None = None
    pipeline_reused: bool | None = None
    mem_after_load_bytes: int | str | None = None
    mem_peak_infer1_bytes: int | str | None = None
    mem_peak_infer2_bytes: int | str | None = None
    memory_allocated_before_release: int | str | None = None
    memory_reserved_before_release: int | str | None = None
    memory_allocated_after_release: int | str | None = None
    memory_reserved_after_release: int | str | None = None
    image1: str | None = None
    image2: str | None = None
    device_used: str | None = None
    on_cpu: bool = False


@dataclass
class Report:
    milestone: str = MILESTONE
    started_at: str = ""
    finished_at: str = ""
    success: bool = False
    failure_stage: str | None = None
    failure_reason: str | None = None
    checkpoint: str = ""
    config_dir: str | None = None
    smoke_params: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    offline_preflight: dict[str, Any] = field(default_factory=dict)
    packaging_risks: list[str] = field(default_factory=list)
    attempts: list[dict[str, Any]] = field(default_factory=list)
    totals: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sync_device(torch: Any, device: Any = None) -> None:
    """Synchronize async ROCm/HIP (or CUDA) work before reading timers/memory."""
    try:
        if device is not None:
            device_type = device.type if hasattr(device, "type") else str(device).split(":")[0]
            if device_type == "cpu":
                return
            torch.cuda.synchronize(device)
        else:
            torch.cuda.synchronize()
    except Exception:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass


def _mem_allocated(torch: Any) -> int | str:
    try:
        return int(torch.cuda.memory_allocated())
    except Exception:
        return "unsupported"


def _mem_reserved(torch: Any) -> int | str:
    try:
        return int(torch.cuda.memory_reserved())
    except Exception:
        return "unsupported"


def _mem_max_allocated(torch: Any) -> int | str:
    try:
        return int(torch.cuda.max_memory_allocated())
    except Exception:
        return "unsupported"


def _reset_peak_mem(torch: Any) -> None:
    try:
        torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def _resolve_hf_snapshot_dir(repo_id: str) -> Path | None:
    try:
        from huggingface_hub import scan_cache_dir
    except Exception:
        return None
    try:
        info = scan_cache_dir()
    except Exception:
        return None
    for repo in info.repos:
        if repo.repo_id != repo_id:
            continue
        best = None
        best_n = -1
        for rev in repo.revisions:
            n = len(rev.files)
            if n > best_n:
                best_n = n
                best = rev
        if best is None:
            return None
        return Path(best.snapshot_path)
    return None


def preflight_offline_configs(
    checkpoint: Path,
    config_dir: Path | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "checkpoint_exists": checkpoint.is_file(),
        "checkpoint_bytes": checkpoint.stat().st_size if checkpoint.is_file() else None,
        "config_dir": str(config_dir) if config_dir else None,
        "config_dir_ok": False,
        "missing_relative_paths": [],
        "hf_cache_repo_id_checked": DEFAULT_CONFIG_REPO_ID,
        "hf_cache_snapshot": None,
        "clip_tokenizer_caches": {},
        "ok": False,
        "blocking_issues": [],
    }

    if not checkpoint.is_file():
        result["blocking_issues"].append(f"checkpoint missing: {checkpoint}")
        return result

    resolved = config_dir
    if resolved is None:
        snap = _resolve_hf_snapshot_dir(DEFAULT_CONFIG_REPO_ID)
        result["hf_cache_snapshot"] = str(snap) if snap else None
        resolved = snap
        result["config_dir"] = str(resolved) if resolved else None

    for rid in (
        "openai/clip-vit-large-patch14",
        "laion/CLIP-ViT-bigG-14-laion2B-39B-b160k",
    ):
        snap = _resolve_hf_snapshot_dir(rid)
        files: list[str] = []
        if snap and snap.is_dir():
            files = sorted(p.name for p in snap.iterdir() if p.is_file())
        result["clip_tokenizer_caches"][rid] = {
            "snapshot": str(snap) if snap else None,
            "files": files,
            "has_config_json": "config.json" in files,
        }

    if resolved is None or not Path(resolved).is_dir():
        result["blocking_issues"].append(
            "No local Diffusers SDXL config directory found. "
            f"from_single_file defaults to repo '{DEFAULT_CONFIG_REPO_ID}' "
            "(model_index.json + tokenizer/text_encoder/unet/vae/scheduler configs). "
            "HF hub cache does not contain this repo. "
            "Pass --config-dir to a local Diffusers-format SDXL tree."
        )
        result["missing_relative_paths"] = list(SDXL_CONFIG_REQUIRED_RELATIVE)
        return result

    missing: list[str] = []
    root = Path(resolved)
    for rel in SDXL_CONFIG_REQUIRED_RELATIVE:
        if not (root / rel).is_file():
            missing.append(rel)
    result["missing_relative_paths"] = missing
    if missing:
        result["blocking_issues"].append(
            f"config dir incomplete: {root}. missing: {', '.join(missing)}"
        )
        return result

    result["config_dir_ok"] = True
    result["ok"] = True
    return result


def collect_environment(torch: Any) -> dict[str, Any]:
    import platform

    import diffusers

    hip = getattr(torch.version, "hip", None)
    cuda_build = getattr(torch.version, "cuda", None)
    device_count = 0
    device_name = None
    total_mem = None
    gcn = None
    try:
        device_count = int(torch.cuda.device_count())
        if device_count > 0:
            device_name = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            total_mem = int(props.total_memory)
            gcn = getattr(props, "gcnArchName", None)
    except Exception as exc:
        device_name = f"error: {exc}"

    backend = "unknown"
    if hip:
        backend = "rocm/hip"
    elif cuda_build:
        backend = "nvidia_cuda"

    vendor_ok = True
    vendor_notes: list[str] = []
    if device_name and "NVIDIA" in str(device_name).upper():
        vendor_ok = False
        vendor_notes.append("device_name contains NVIDIA")
    if hip and device_name and "AMD" not in str(device_name).upper():
        vendor_notes.append("HIP build but device_name lacks AMD")
    if hip and backend == "nvidia_cuda":
        vendor_ok = False
        vendor_notes.append("inconsistent backend labeling")

    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_version_hip": hip,
        "torch_version_cuda": cuda_build,
        "diffusers": diffusers.__version__,
        "device_backend": backend,
        "torch_cuda_is_available": bool(torch.cuda.is_available()),
        "device_count": device_count,
        "device_name": device_name,
        "device_total_memory_bytes": total_mem,
        "gcn_arch_name": gcn,
        "vendor_report_ok": vendor_ok,
        "vendor_notes": vendor_notes,
        "note": (
            "On ROCm builds PyTorch still exposes torch.cuda.* APIs; "
            "device_backend/hip/device_name are authoritative, not 'NVIDIA CUDA'."
        ),
    }


def default_packaging_risks() -> list[str]:
    return [
        "ROCm/HIP runtime DLLs (hipblas, rocblas, etc.) are outside a normal "
        "PyInstaller collect and often require onedir + explicit binary hooks.",
        "torch 2.9+rocm wheel is large; single-file EXE is high-risk vs onedir.",
        "from_single_file still needs a local Diffusers config tree (or cached "
        "snapshot); configs must ship beside the app or be installed offline.",
        "HF_HUB_OFFLINE must remain enforced in packaged builds to avoid silent Hub access.",
        "AMD driver / ROCm version skew between build machine and user machine "
        "can break GPU init even if Python deps match.",
        "Do not assume torch.cuda.* implies NVIDIA; packaging diagnostics must "
        "print hip + device_name.",
        "RX 9070 XT gate uses bfloat16 only; float16 historically produces noise.",
    ]


def load_pipeline(
    torch: Any,
    checkpoint: Path,
    config_dir: Path,
    dtype: Any,
    device: Any,
) -> Any:
    from diffusers import StableDiffusionXLPipeline

    pipe = StableDiffusionXLPipeline.from_single_file(
        str(checkpoint),
        config=str(config_dir),
        torch_dtype=dtype,
        local_files_only=True,
        use_safetensors=True,
    )
    pipe = pipe.to(device)
    return pipe


def run_infer(
    torch: Any,
    pipe: Any,
    device: Any,
    generator: Any,
) -> Any:
    result = pipe(
        prompt=SMOKE_PARAMS["prompt"],
        negative_prompt=SMOKE_PARAMS["negative_prompt"],
        width=SMOKE_PARAMS["width"],
        height=SMOKE_PARAMS["height"],
        num_inference_steps=SMOKE_PARAMS["steps"],
        guidance_scale=SMOKE_PARAMS["guidance_scale"],
        generator=generator,
    )
    _sync_device(torch, device)
    return result.images[0]


def try_bf16_run(
    torch: Any,
    checkpoint: Path,
    config_dir: Path,
    out_dir: Path,
) -> AttemptRecord:
    dtype_name = "bfloat16"
    dtype = torch.bfloat16
    seed1, seed2 = SMOKE_PARAMS["seeds"]
    attempt = AttemptRecord(dtype=dtype_name, ok=False, seed1=seed1, seed2=seed2)

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        attempt.error = "no GPU device available via torch.cuda"
        attempt.on_cpu = True
        return attempt

    device = torch.device("cuda:0")
    attempt.device_used = str(device)

    if device.type == "cpu":
        attempt.on_cpu = True
        attempt.error = "resolved device is CPU"
        return attempt

    pipe = None
    img1 = None
    img2 = None
    gen1 = None
    gen2 = None
    result_holder = None

    _reset_peak_mem(torch)

    try:
        _sync_device(torch, device)
        t0 = time.perf_counter()
        pipe = load_pipeline(torch, checkpoint, config_dir, dtype, device)
        _sync_device(torch, device)
        attempt.load_seconds = time.perf_counter() - t0
        attempt.mem_after_load_bytes = _mem_allocated(torch)
        attempt.pipe_id_first = hex(id(pipe))

        _reset_peak_mem(torch)
        gen1 = torch.Generator(device=device).manual_seed(seed1)
        _sync_device(torch, device)
        t1 = time.perf_counter()
        img1 = run_infer(torch, pipe, device, gen1)
        attempt.infer1_seconds = time.perf_counter() - t1
        attempt.mem_peak_infer1_bytes = _mem_max_allocated(torch)
        path1 = out_dir / f"m21b_gate_1_{dtype_name}_seed{seed1}.png"
        img1.save(path1)
        attempt.image1 = str(path1)

        _reset_peak_mem(torch)
        attempt.pipe_id_second = hex(id(pipe))
        attempt.pipeline_reused = True
        gen2 = torch.Generator(device=device).manual_seed(seed2)
        _sync_device(torch, device)
        t2 = time.perf_counter()
        img2 = run_infer(torch, pipe, device, gen2)
        attempt.infer2_seconds = time.perf_counter() - t2
        attempt.mem_peak_infer2_bytes = _mem_max_allocated(torch)
        path2 = out_dir / f"m21b_gate_2_{dtype_name}_seed{seed2}.png"
        img2.save(path2)
        attempt.image2 = str(path2)

        # Release protocol: sync → snapshot before → drop refs → gc → empty → sync → after
        _sync_device(torch, device)
        attempt.memory_allocated_before_release = _mem_allocated(torch)
        attempt.memory_reserved_before_release = _mem_reserved(torch)

        del pipe, img1, img2, gen1, gen2, result_holder
        pipe = None
        img1 = None
        img2 = None
        gen1 = None
        gen2 = None
        result_holder = None
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        _sync_device(torch, device)
        attempt.memory_allocated_after_release = _mem_allocated(torch)
        attempt.memory_reserved_after_release = _mem_reserved(torch)

        attempt.ok = True
        return attempt
    except Exception as exc:
        attempt.error = f"{type(exc).__name__}: {exc}"
        try:
            _sync_device(torch, device)
            if attempt.memory_allocated_before_release is None:
                attempt.memory_allocated_before_release = _mem_allocated(torch)
                attempt.memory_reserved_before_release = _mem_reserved(torch)
            del pipe, img1, img2, gen1, gen2, result_holder
            gc.collect()
            torch.cuda.empty_cache()
            _sync_device(torch, device)
            attempt.memory_allocated_after_release = _mem_allocated(torch)
            attempt.memory_reserved_after_release = _mem_reserved(torch)
        except Exception:
            pass
        return attempt


def write_report_md(report: Report, path: Path) -> None:
    lines: list[str] = []
    lines.append("# DoroFill M2.1b-gate AMD Diffusers Report")
    lines.append("")
    lines.append(f"- started_at: `{report.started_at}`")
    lines.append(f"- finished_at: `{report.finished_at}`")
    lines.append(f"- success: **{report.success}**")
    if report.failure_stage:
        lines.append(f"- failure_stage: `{report.failure_stage}`")
    if report.failure_reason:
        lines.append(f"- failure_reason: {report.failure_reason}")
    lines.append("")
    lines.append("## Environment")
    for k, v in report.environment.items():
        lines.append(f"- {k}: `{v}`")
    lines.append("")
    lines.append("## Smoke params (fixed)")
    for k, v in report.smoke_params.items():
        lines.append(f"- {k}: `{v}`")
    lines.append("")
    lines.append("## Offline preflight")
    lines.append("```json")
    lines.append(json.dumps(report.offline_preflight, ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("## Attempts")
    if not report.attempts:
        lines.append("_No dtype attempts (stopped at preflight)._")
    for i, att in enumerate(report.attempts, 1):
        lines.append(f"### Attempt {i}: dtype=`{att.get('dtype')}` ok=`{att.get('ok')}`")
        for k, v in att.items():
            if k == "dtype":
                continue
            lines.append(f"- {k}: `{v}`")
        lines.append("")
    lines.append("## Totals")
    for k, v in report.totals.items():
        lines.append(f"- {k}: `{v}`")
    lines.append("")
    lines.append("## Packaging risks (not packaged this round)")
    for item in report.packaging_risks:
        lines.append(f"- {item}")
    lines.append("")
    if report.notes:
        lines.append("## Notes")
        for n in report.notes:
            lines.append(f"- {n}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="M2.1b-gate AMD Diffusers BF16 offline gate")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument(
        "--config-dir",
        type=Path,
        default=DEFAULT_CONFIG_DIR,
        help="Local Diffusers-format SDXL config tree (model_index.json, ...)",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("logs/m21b_gate_amd_diffusers"),
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    report = Report(
        started_at=_utc_now(),
        checkpoint=str(args.checkpoint),
        smoke_params=dict(SMOKE_PARAMS),
        packaging_risks=default_packaging_risks(),
        notes=[
            "M2.1b-gate: fixed bfloat16 only; no float16/float32 fallback.",
            "Release check: allocated should drop substantially; reserved need not be zero.",
        ],
    )
    wall0 = time.perf_counter()

    import torch

    report.environment = collect_environment(torch)

    if not report.environment.get("vendor_report_ok", True):
        report.failure_stage = "device_vendor"
        report.failure_reason = (
            "GPU vendor reporting failed checks: "
            + ", ".join(report.environment.get("vendor_notes") or [])
        )
        report.finished_at = _utc_now()
        report.totals["wall_seconds"] = time.perf_counter() - wall0
        _persist(report, out_dir)
        return 2

    if report.environment.get("device_backend") != "rocm/hip":
        report.notes.append(
            f"expected rocm/hip backend for this milestone; got "
            f"{report.environment.get('device_backend')}"
        )

    pre = preflight_offline_configs(args.checkpoint, args.config_dir)
    report.offline_preflight = pre
    report.config_dir = pre.get("config_dir")

    if not pre.get("ok"):
        report.failure_stage = "offline_preflight"
        report.failure_reason = "; ".join(pre.get("blocking_issues") or ["preflight failed"])
        report.notes.append(
            "Stopped before from_single_file. No Hub download attempted. "
            "Checkpoint path was not moved or renamed."
        )
        report.finished_at = _utc_now()
        report.totals["wall_seconds"] = time.perf_counter() - wall0
        _persist(report, out_dir)
        print(report.failure_reason, file=sys.stderr)
        return 3

    config_dir = Path(pre["config_dir"])
    print(f"[{MILESTONE}] trying dtype=bfloat16 only", flush=True)
    attempt = try_bf16_run(torch, args.checkpoint, config_dir, out_dir)
    report.attempts.append(asdict(attempt))

    report.finished_at = _utc_now()
    report.totals["wall_seconds"] = time.perf_counter() - wall0

    if attempt.on_cpu:
        report.failure_stage = "cpu_fallback"
        report.failure_reason = "fell back to CPU; GPU acceptance fails"
    elif attempt.ok:
        report.success = True
        report.totals["winning_dtype"] = attempt.dtype
        report.totals["load_seconds"] = attempt.load_seconds
        report.totals["infer1_seconds"] = attempt.infer1_seconds
        report.totals["infer2_seconds"] = attempt.infer2_seconds
        report.totals["memory_allocated_before_release"] = (
            attempt.memory_allocated_before_release
        )
        report.totals["memory_reserved_before_release"] = (
            attempt.memory_reserved_before_release
        )
        report.totals["memory_allocated_after_release"] = (
            attempt.memory_allocated_after_release
        )
        report.totals["memory_reserved_after_release"] = (
            attempt.memory_reserved_after_release
        )
        report.notes.append("Accepted dtype=bfloat16 (M2.1b-gate, no fallback).")
    else:
        report.failure_stage = "inference"
        report.failure_reason = attempt.error or "bfloat16 load/infer failed"

    _persist(report, out_dir)
    return 0 if report.success else 1


def _persist(report: Report, out_dir: Path) -> None:
    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"
    payload = asdict(report)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report_md(report, md_path)
    print(f"[{MILESTONE}] wrote {json_path}")
    print(f"[{MILESTONE}] wrote {md_path}")
    print(f"[{MILESTONE}] success={report.success}")


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(99)
