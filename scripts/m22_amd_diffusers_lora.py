#!/usr/bin/env python3
"""M2.2: single LoRA minimal validation on ROCm A1 (offline, deletable).

Independent / deletable. Does NOT touch GenerationService, Router, UI, or ComfyUI.
Does NOT modify src/dorofill/**.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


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
DEFAULT_LORA = Path(
    r"E:\dorotool\data\doro\train\m4_v1_training_runs"
    r"\v1_20260716_r1_frozen_retry2\animagine_xl4_rank16_1500"
    r"\doro_m4_v1_rank16_step1500.safetensors"
)
EXPECTED_LORA_SHA256 = (
    "d7366dabecc111aff074e44d264d326f9e0b5f3a79198ee93e1399d54e40c1c0"
)
EXPECTED_LORA_BYTES = 85439124

# Same geometry/steps/seed/dtype as M2.1b-gate; prompt includes trigger for LoRA visibility.
SMOKE = {
    "prompt": (
        "drx_doro, a small white quadrupedal chibi creature with fluffy pink hair, "
        "looking at viewer, simple background, masterpiece, best quality"
    ),
    "negative_prompt": (
        "lowres, bad anatomy, bad hands, text, error, missing fingers, "
        "extra digit, fewer digits, cropped, worst quality, low quality, "
        "watermark, logo, signature"
    ),
    "seed": 42,
    "width": 768,
    "height": 768,
    "steps": 8,
    "guidance_scale": 5.0,
    "dtype": "bfloat16",
    "adapter_name": "doro",
    "weights": (0.0, 0.7, 1.0),
}

MILESTONE = "M2.2"
STAGE_ORDER = (
    "baseline",
    "weight_0.0",
    "weight_0.7",
    "weight_1.0",
    "recovery",
)


@dataclass
class ImageRecord:
    stage: str
    ok: bool
    error: str | None = None
    path: str | None = None
    seed: int | None = None
    lora_loaded: bool | None = None
    adapter_weight: float | None = None
    infer_seconds: float | None = None
    memory_allocated: int | str | None = None
    memory_reserved: int | str | None = None
    pipe_id: str | None = None
    generator_id: str | None = None
    sha256: str | None = None
    image_mean: float | None = None
    image_std: float | None = None
    overall_std: float | None = None
    is_constant_like: bool | None = None
    mean_abs_diff_vs_baseline: float | None = None
    max_abs_diff_vs_baseline: float | None = None
    soft_flags: list[str] = field(default_factory=list)


@dataclass
class Report:
    milestone: str = MILESTONE
    started_at: str = ""
    finished_at: str = ""
    success: bool = False
    await_human_vision: bool = True
    failure_stage: str | None = None
    failure_reason: str | None = None
    checkpoint: str = ""
    config_dir: str | None = None
    lora_path: str = ""
    smoke_params: dict[str, Any] = field(default_factory=dict)
    environment: dict[str, Any] = field(default_factory=dict)
    peft: dict[str, Any] = field(default_factory=dict)
    lora_load: dict[str, Any] = field(default_factory=dict)
    stages: list[dict[str, Any]] = field(default_factory=list)
    memory_release: dict[str, Any] = field(default_factory=dict)
    auto_gate: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sync(torch: Any, device: Any = None) -> None:
    try:
        if device is not None:
            if getattr(device, "type", None) == "cpu":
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


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def collect_environment(torch: Any) -> dict[str, Any]:
    import platform

    import diffusers
    import peft

    hip = getattr(torch.version, "hip", None)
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

    return {
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_version_hip": hip,
        "diffusers": diffusers.__version__,
        "peft": peft.__version__,
        "device_backend": "rocm/hip" if hip else "unknown",
        "torch_cuda_is_available": bool(torch.cuda.is_available()),
        "device_count": device_count,
        "device_name": device_name,
        "device_total_memory_bytes": total_mem,
        "gcn_arch_name": gcn,
    }


def image_stats_from_pil(img: Any, path: Path) -> dict[str, Any]:
    import numpy as np

    arr = np.asarray(img)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    overall_std = float(arr.astype("float64").std())
    image_mean = float(arr.astype("float64").mean())
    return {
        "sha256": digest,
        "image_mean": image_mean,
        "image_std": overall_std,
        "overall_std": overall_std,
        "is_constant_like": overall_std < 1e-6,
        "array": arr,
    }


def pixel_diff_vs_baseline(arr: Any, baseline_arr: Any | None) -> tuple[float | None, float | None]:
    if baseline_arr is None:
        return None, None
    import numpy as np

    a = arr.astype("float64")
    b = baseline_arr.astype("float64")
    if a.shape != b.shape:
        return None, None
    d = np.abs(a - b)
    return float(d.mean()), float(d.max())


def load_pipeline(torch: Any, checkpoint: Path, config_dir: Path, dtype: Any, device: Any) -> Any:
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


def run_infer(torch: Any, pipe: Any, device: Any, generator: Any) -> Any:
    result = pipe(
        prompt=SMOKE["prompt"],
        negative_prompt=SMOKE["negative_prompt"],
        width=SMOKE["width"],
        height=SMOKE["height"],
        num_inference_steps=SMOKE["steps"],
        guidance_scale=SMOKE["guidance_scale"],
        generator=generator,
    )
    _sync(torch, device)
    return result.images[0]


class _LogCapture(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.DEBUG)
        self.records: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.records.append(self.format(record))
        except Exception:
            pass


def load_lora_with_diagnostics(pipe: Any, lora_path: Path, adapter_name: str) -> dict[str, Any]:
    # Offline mode requires an explicit weight_name; pass parent dir + basename.
    lora_dir = str(lora_path.parent)
    weight_name = lora_path.name
    info: dict[str, Any] = {
        "adapter_name": adapter_name,
        "path": str(lora_path),
        "lora_dir": lora_dir,
        "weight_name": weight_name,
        "ok": False,
        "load_seconds": None,
        "error": None,
        "log_lines": [],
        "state_dict_keys": None,
        "unexpected_key_hints": [],
        "missing_key_hints": [],
    }
    capture = _LogCapture()
    capture.setFormatter(logging.Formatter("%(name)s: %(message)s"))
    loggers = [
        logging.getLogger("diffusers"),
        logging.getLogger("peft"),
        logging.getLogger("transformers"),
    ]
    prev_levels = []
    for lg in loggers:
        prev_levels.append(lg.level)
        lg.setLevel(logging.DEBUG)
        lg.addHandler(capture)

    # Preflight: can we parse LoRA state dict?
    try:
        state_dict, network_alphas = pipe.lora_state_dict(
            lora_dir,
            weight_name=weight_name,
            local_files_only=True,
        )
        keys = list(state_dict.keys())
        info["state_dict_keys"] = len(keys)
        info["network_alphas_present"] = network_alphas is not None
        bad_format = [k for k in keys if "lora" not in k.lower()]
        if bad_format:
            info["error"] = f"invalid LoRA key format samples: {bad_format[:8]}"
            return info
    except Exception as exc:
        info["error"] = f"lora_state_dict failed: {type(exc).__name__}: {exc}"
        return info

    t0 = time.perf_counter()
    try:
        pipe.load_lora_weights(
            lora_dir,
            weight_name=weight_name,
            adapter_name=adapter_name,
            local_files_only=True,
        )
        info["load_seconds"] = time.perf_counter() - t0
        info["ok"] = True
    except Exception as exc:
        info["load_seconds"] = time.perf_counter() - t0
        info["error"] = f"{type(exc).__name__}: {exc}"
        info["ok"] = False
    finally:
        for lg, level in zip(loggers, prev_levels):
            lg.removeHandler(capture)
            lg.setLevel(level)

    info["log_lines"] = capture.records[-80:]
    joined = "\n".join(capture.records).lower()
    for token in ("unexpected", "missing keys", "shape", "mismatch", "incompatible"):
        if token in joined:
            info["unexpected_key_hints"].append(token)
    return info


def evaluate_auto_gate(stages: list[ImageRecord], mem: dict[str, Any]) -> dict[str, Any]:
    """Soft automatic gates; human vision remains authoritative for LoRA identity."""
    by = {s.stage: s for s in stages}
    reasons: list[str] = []
    notes: list[str] = []

    for name in STAGE_ORDER:
        s = by.get(name)
        if s is None or not s.ok:
            reasons.append(f"missing_or_failed:{name}")
            continue
        if s.is_constant_like:
            reasons.append(f"constant_image:{name}")
        if (s.overall_std or 0) < 1.0:
            reasons.append(f"low_std:{name}:{s.overall_std}")

    base = by.get("baseline")
    w0 = by.get("weight_0.0")
    w07 = by.get("weight_0.7")
    w10 = by.get("weight_1.0")
    rec = by.get("recovery")

    def mad(s: ImageRecord | None) -> float | None:
        return None if s is None else s.mean_abs_diff_vs_baseline

    mad0 = mad(w0)
    mad07 = mad(w07)
    mad10 = mad(w10)
    mad_rec = mad(rec)

    # Relative closeness / effect: soft, not a fixed <8/255 hard floor.
    if mad0 is not None and mad07 is not None and mad10 is not None:
        effect = max(mad07, mad10)
        if effect < 1.0:
            reasons.append(
                f"lora_effect_too_small: max(mad_0.7,mad_1.0)={effect:.4f}"
            )
        if mad0 > 0 and effect > 0 and effect < (2.0 * mad0):
            reasons.append(
                f"lora_effect_not_clearly_above_w0: effect={effect:.4f} mad0={mad0:.4f}"
            )
        notes.append(
            f"soft_compare mad0={mad0:.4f} mad0.7={mad07:.4f} "
            f"mad1.0={mad10:.4f} mad_recovery={mad_rec}"
        )
        if mad_rec is not None and mad0 is not None:
            # recovery should be in the same ballpark as w0 (both near baseline)
            if mad_rec > max(8.0, 3.0 * mad0 + 2.0) and mad_rec > 4.0:
                reasons.append(
                    f"recovery_not_close: mad_recovery={mad_rec:.4f} mad0={mad0:.4f}"
                )
        if mad0 is not None and mad0 > 12.0:
            reasons.append(f"w0_far_from_baseline: mad0={mad0:.4f}")

    alloc_before = mem.get("memory_allocated_before_release")
    alloc_after = mem.get("memory_allocated_after_release")
    if isinstance(alloc_before, int) and isinstance(alloc_after, int):
        if alloc_before > 0 and alloc_after > alloc_before * 0.5:
            reasons.append(
                f"vram_not_released: before={alloc_before} after={alloc_after}"
            )
        notes.append(f"vram_alloc_before={alloc_before} after={alloc_after}")

    pipe_ids = {s.pipe_id for s in stages if s.pipe_id}
    if len(pipe_ids) != 1:
        reasons.append(f"pipeline_not_reused: {sorted(pipe_ids)}")

    # Note: Generator object ids may collide after del/GC; do not treat id reuse as failure.
    # Freshness is guaranteed by constructing torch.Generator(...).manual_seed(seed) each stage.
    notes.append("fresh_generator_per_stage=manual_seed(42)_each_call")

    return {
        "ok_auto": len(reasons) == 0,
        "fail_reasons": reasons,
        "notes": notes,
        "await_human_vision": True,
        "metrics": {
            "mad_weight_0.0": mad0,
            "mad_weight_0.7": mad07,
            "mad_weight_1.0": mad10,
            "mad_recovery": mad_rec,
        },
    }


def write_report_md(report: Report, path: Path) -> None:
    lines: list[str] = [
        "# DoroFill M2.2 Single LoRA Report",
        "",
        f"- started_at: `{report.started_at}`",
        f"- finished_at: `{report.finished_at}`",
        f"- success: **{report.success}**",
        f"- await_human_vision: **{report.await_human_vision}**",
    ]
    if report.failure_stage:
        lines.append(f"- failure_stage: `{report.failure_stage}`")
    if report.failure_reason:
        lines.append(f"- failure_reason: {report.failure_reason}")
    lines += ["", "## Paths", ""]
    lines.append(f"- checkpoint: `{report.checkpoint}`")
    lines.append(f"- config_dir: `{report.config_dir}`")
    lines.append(f"- lora: `{report.lora_path}`")
    lines += ["", "## LoRA load", ""]
    for k, v in report.lora_load.items():
        if k == "log_lines":
            continue
        lines.append(f"- {k}: `{v}`")
    lines += ["", "## Stages", ""]
    for s in report.stages:
        lines.append(f"### {s.get('stage')}")
        for key in (
            "ok",
            "path",
            "adapter_weight",
            "infer_seconds",
            "sha256",
            "image_mean",
            "image_std",
            "mean_abs_diff_vs_baseline",
            "max_abs_diff_vs_baseline",
            "memory_allocated",
            "memory_reserved",
            "error",
        ):
            if key in s:
                lines.append(f"- {key}: `{s[key]}`")
        lines.append("")
    lines += ["## Memory release", ""]
    for k, v in report.memory_release.items():
        lines.append(f"- {k}: `{v}`")
    lines += ["", "## Auto gate", ""]
    for k, v in report.auto_gate.items():
        lines.append(f"- {k}: `{v}`")
    if report.notes:
        lines += ["", "## Notes", ""]
        for n in report.notes:
            lines.append(f"- {n}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def persist(report: Report, out_dir: Path) -> None:
    json_path = out_dir / "report.json"
    md_path = out_dir / "report.md"
    json_path.write_text(
        json.dumps(asdict(report), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_report_md(report, md_path)
    print(f"[{MILESTONE}] wrote {json_path}", flush=True)
    print(f"[{MILESTONE}] wrote {md_path}", flush=True)
    print(f"[{MILESTONE}] success={report.success}", flush=True)


def fail(report: Report, out_dir: Path, stage: str, reason: str, code: int = 1) -> int:
    report.success = False
    report.failure_stage = stage
    report.failure_reason = reason
    report.finished_at = _utc_now()
    persist(report, out_dir)
    print(f"[{MILESTONE}] FAIL [{stage}] {reason}", file=sys.stderr, flush=True)
    return code


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="M2.2 single LoRA AMD Diffusers validation")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG_DIR)
    p.add_argument("--lora", type=Path, default=DEFAULT_LORA)
    p.add_argument("--out-dir", type=Path, default=Path("logs/m22_amd_diffusers_lora"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    report = Report(
        started_at=_utc_now(),
        checkpoint=str(args.checkpoint),
        config_dir=str(args.config_dir),
        lora_path=str(args.lora),
        smoke_params=dict(SMOKE),
        notes=[
            "M2.2 single LoRA: one base pipeline, fresh Generator(seed=42) per image.",
            "Soft auto metrics only; LoRA character effect requires human vision.",
            "Frozen deps must not change when installing peft (checked outside this script).",
        ],
    )
    wall0 = time.perf_counter()

    if not args.checkpoint.is_file():
        return fail(report, out_dir, "preflight", f"checkpoint missing: {args.checkpoint}")
    if not (args.config_dir / "model_index.json").is_file():
        return fail(report, out_dir, "preflight", f"config dir incomplete: {args.config_dir}")
    if not args.lora.is_file():
        return fail(report, out_dir, "preflight", f"lora missing: {args.lora}")

    lora_bytes = args.lora.stat().st_size
    lora_sha = _file_sha256(args.lora)
    if lora_bytes != EXPECTED_LORA_BYTES or lora_sha != EXPECTED_LORA_SHA256:
        return fail(
            report,
            out_dir,
            "preflight",
            f"lora hash/size mismatch: size={lora_bytes} sha={lora_sha}",
        )

    try:
        import peft
        import torch
    except Exception as exc:
        return fail(report, out_dir, "import", f"{type(exc).__name__}: {exc}")

    report.peft = {"version": peft.__version__, "module": getattr(peft, "__file__", None)}
    report.environment = collect_environment(torch)

    if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
        return fail(report, out_dir, "device", "no GPU via torch.cuda")

    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    adapter = SMOKE["adapter_name"]
    seed = int(SMOKE["seed"])

    pipe = None
    baseline_arr = None
    records: list[ImageRecord] = []

    try:
        print(f"[{MILESTONE}] loading pipeline BF16 ...", flush=True)
        _sync(torch, device)
        t_load = time.perf_counter()
        pipe = load_pipeline(torch, args.checkpoint, args.config_dir, dtype, device)
        _sync(torch, device)
        pipe_load_s = time.perf_counter() - t_load
        pipe_id = hex(id(pipe))
        report.notes.append(f"pipeline_load_seconds={pipe_load_s:.4f}")
        report.notes.append(f"pipe_id={pipe_id}")
        print(f"[{MILESTONE}] pipeline loaded in {pipe_load_s:.3f}s id={pipe_id}", flush=True)

        def generate_stage(
            stage: str,
            *,
            lora_loaded: bool,
            adapter_weight: float | None,
        ) -> ImageRecord:
            nonlocal baseline_arr
            rec = ImageRecord(
                stage=stage,
                ok=False,
                seed=seed,
                lora_loaded=lora_loaded,
                adapter_weight=adapter_weight,
                pipe_id=pipe_id,
            )
            print(f"[{MILESTONE}] generate {stage} ...", flush=True)
            # Fresh generator every time — never reuse a consumed Generator.
            gen = torch.Generator(device=device).manual_seed(seed)
            rec.generator_id = hex(id(gen))
            _sync(torch, device)
            t0 = time.perf_counter()
            img = run_infer(torch, pipe, device, gen)
            rec.infer_seconds = time.perf_counter() - t0
            rec.memory_allocated = _mem_allocated(torch)
            rec.memory_reserved = _mem_reserved(torch)

            out_path = out_dir / f"m22_{stage}_seed{seed}.png"
            img.save(out_path)
            rec.path = str(out_path)
            stats = image_stats_from_pil(img, out_path)
            rec.sha256 = stats["sha256"]
            rec.image_mean = stats["image_mean"]
            rec.image_std = stats["image_std"]
            rec.overall_std = stats["overall_std"]
            rec.is_constant_like = stats["is_constant_like"]

            if stage == "baseline":
                baseline_arr = stats["array"]
                rec.mean_abs_diff_vs_baseline = 0.0
                rec.max_abs_diff_vs_baseline = 0.0
            else:
                mad, mx = pixel_diff_vs_baseline(stats["array"], baseline_arr)
                rec.mean_abs_diff_vs_baseline = mad
                rec.max_abs_diff_vs_baseline = mx

            if rec.is_constant_like or (rec.overall_std or 0) < 1.0:
                rec.error = (
                    f"invalid image: constant_like={rec.is_constant_like} "
                    f"std={rec.overall_std}"
                )
                rec.ok = False
                return rec

            rec.ok = True
            # Drop PIL ASAP; keep only numpy baseline.
            del img, gen
            return rec

        # 1) baseline (no LoRA)
        rec = generate_stage("baseline", lora_loaded=False, adapter_weight=None)
        records.append(rec)
        report.stages = [asdict(r) for r in records]
        if not rec.ok:
            return fail(report, out_dir, "baseline", rec.error or "baseline failed")

        # 2) load LoRA once
        print(f"[{MILESTONE}] loading LoRA ...", flush=True)
        _sync(torch, device)
        lora_info = load_lora_with_diagnostics(pipe, args.lora, adapter)
        report.lora_load = lora_info
        if not lora_info.get("ok"):
            return fail(
                report,
                out_dir,
                "lora_load",
                lora_info.get("error") or "load_lora_weights failed",
            )
        if lora_info.get("unexpected_key_hints"):
            # soft warn; hard fail only if load itself failed
            report.notes.append(
                "lora_load log contained: " + ",".join(lora_info["unexpected_key_hints"])
            )

        # 3) weight matrix
        for w in SMOKE["weights"]:
            stage = f"weight_{w}"
            try:
                pipe.set_adapters([adapter], adapter_weights=[float(w)])
            except Exception as exc:
                return fail(
                    report,
                    out_dir,
                    stage,
                    f"set_adapters failed: {type(exc).__name__}: {exc}",
                )
            rec = generate_stage(stage, lora_loaded=True, adapter_weight=float(w))
            records.append(rec)
            report.stages = [asdict(r) for r in records]
            if not rec.ok:
                return fail(report, out_dir, stage, rec.error or f"{stage} failed")

        # 4) unload + recovery
        print(f"[{MILESTONE}] unloading LoRA ...", flush=True)
        try:
            pipe.unload_lora_weights()
            report.lora_load["unload_ok"] = True
        except Exception as exc:
            report.lora_load["unload_ok"] = False
            return fail(
                report,
                out_dir,
                "unload",
                f"unload_lora_weights failed: {type(exc).__name__}: {exc}",
            )

        rec = generate_stage("recovery", lora_loaded=False, adapter_weight=None)
        records.append(rec)
        report.stages = [asdict(r) for r in records]
        if not rec.ok:
            return fail(report, out_dir, "recovery", rec.error or "recovery failed")

        # 5) release protocol
        _sync(torch, device)
        mem_before_alloc = _mem_allocated(torch)
        mem_before_reserved = _mem_reserved(torch)
        del pipe
        pipe = None
        baseline_arr = None
        gc.collect()
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        _sync(torch, device)
        mem_after_alloc = _mem_allocated(torch)
        mem_after_reserved = _mem_reserved(torch)
        report.memory_release = {
            "memory_allocated_before_release": mem_before_alloc,
            "memory_reserved_before_release": mem_before_reserved,
            "memory_allocated_after_release": mem_after_alloc,
            "memory_reserved_after_release": mem_after_reserved,
        }

        gate = evaluate_auto_gate(records, report.memory_release)
        report.auto_gate = gate
        report.notes.extend(gate.get("notes") or [])
        report.finished_at = _utc_now()
        report.auto_gate["wall_seconds"] = time.perf_counter() - wall0

        if not gate.get("ok_auto"):
            return fail(
                report,
                out_dir,
                "auto_gate",
                "; ".join(gate.get("fail_reasons") or ["auto gate failed"]),
            )

        report.success = True
        report.await_human_vision = True
        persist(report, out_dir)
        return 0

    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
        tb = traceback.format_exc()
        report.notes.append(tb[-2000:])
        # best-effort release
        try:
            if pipe is not None:
                del pipe
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass
        # Classify common fatals
        low = err.lower()
        stage = "runtime"
        if "out of memory" in low or "oom" in low:
            stage = "oom"
        elif "shape" in low and "mismatch" in low:
            stage = "shape_mismatch"
        return fail(report, out_dir, stage, err, code=1)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(99)
