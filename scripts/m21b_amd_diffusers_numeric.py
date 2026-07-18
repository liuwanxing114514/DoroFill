#!/usr/bin/env python3
"""M2.1b: ROCm + SDXL numeric validity / dtype matrix (offline, deletable)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
import warnings
from contextlib import contextmanager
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
DEFAULT_CONFIG = Path(
    r"D:\app\models\diffusers-configs\stable-diffusion-xl-base-1.0@46216598"
)

SMOKE = {
    "prompt": (
        "1girl, solo, anime style, simple background, looking at viewer, "
        "masterpiece, best quality"
    ),
    "negative_prompt": (
        "lowres, bad anatomy, bad hands, text, error, missing fingers, "
        "extra digit, fewer digits, cropped, worst quality, low quality"
    ),
    "width": 768,
    "height": 768,
    "steps": 8,
    "guidance_scale": 5.0,
    "seeds": (42, 43),
}

NUMERIC_WARNING_KEYWORDS = (
    "overflow",
    "invalid cast",
    "invalid value",
    "nan",
    "inf",
    "non-finite",
    "non finite",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sync(torch: Any, device: Any) -> None:
    if device is None or getattr(device, "type", "cpu") == "cpu":
        return
    try:
        torch.cuda.synchronize(device)
    except Exception:
        try:
            torch.cuda.synchronize()
        except Exception:
            pass


def mem_alloc(torch: Any) -> int | str:
    try:
        return int(torch.cuda.memory_allocated())
    except Exception:
        return "unsupported"


def mem_peak(torch: Any) -> int | str:
    try:
        return int(torch.cuda.max_memory_allocated())
    except Exception:
        return "unsupported"


def reset_peak(torch: Any) -> None:
    try:
        torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def tensor_stats(t: Any) -> dict[str, Any]:
    import torch

    if t is None:
        return {"error": "None"}
    if not torch.is_tensor(t):
        return {"error": f"not_tensor:{type(t)}"}
    x = t.detach()
    flat = x.float().reshape(-1)
    finite = torch.isfinite(flat)
    n = int(flat.numel())
    nan_n = int(torch.isnan(flat).sum().item())
    inf_n = int(torch.isinf(flat).sum().item())
    if bool(finite.any()):
        fvals = flat[finite]
        amin = float(fvals.min().item())
        amax = float(fvals.max().item())
        mean = float(fvals.mean().item())
        std = float(fvals.std(unbiased=False).item()) if fvals.numel() > 1 else 0.0
    else:
        amin = amax = mean = std = None
    # stable digest on CPU float16 bytes of a downsampled view if huge
    digest_src = x.detach().float().cpu().contiguous().numpy().tobytes()
    digest = hashlib.sha256(digest_src).hexdigest()
    return {
        "shape": list(x.shape),
        "dtype": str(x.dtype).replace("torch.", ""),
        "device": str(x.device),
        "min": amin,
        "max": amax,
        "mean": mean,
        "std": std,
        "nan": nan_n,
        "inf": inf_n,
        "numel": n,
        "sha256": digest,
        "all_finite": nan_n == 0 and inf_n == 0,
    }


def image_stats(path: Path) -> dict[str, Any]:
    import numpy as np
    from PIL import Image

    im = Image.open(path)
    arr = np.asarray(im)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    ch_stats = {}
    if arr.ndim == 3:
        for i, name in enumerate("RGB"[: arr.shape[2]]):
            c = arr[:, :, i].astype("float64")
            ch_stats[name] = {
                "min": float(c.min()),
                "max": float(c.max()),
                "mean": float(c.mean()),
                "std": float(c.std()),
            }
        flat = arr.reshape(-1, arr.shape[-1])
        # approximate unique count capped
        uniq = len({tuple(row) for row in flat[:: max(1, len(flat) // 50000)]})
        uniq_note = "sampled" if len(flat) > 50000 else "exact_or_near"
        if len(flat) <= 200000:
            uniq = len({tuple(row) for row in flat})
            uniq_note = "exact"
    else:
        c = arr.astype("float64")
        ch_stats["L"] = {
            "min": float(c.min()),
            "max": float(c.max()),
            "mean": float(c.mean()),
            "std": float(c.std()),
        }
        uniq = int(len(np.unique(arr)))
        uniq_note = "exact"
    overall_std = float(arr.astype("float64").std())
    return {
        "path": str(path),
        "size": list(im.size),
        "mode": im.mode,
        "bytes": path.stat().st_size,
        "sha256": digest,
        "channels": ch_stats,
        "overall_std": overall_std,
        "approx_unique_colors": uniq,
        "unique_note": uniq_note,
        "is_constant_like": overall_std < 1e-6,
    }


def is_numeric_warning(msg: str) -> bool:
    low = msg.lower()
    return any(k in low for k in NUMERIC_WARNING_KEYWORDS)


@contextmanager
def capture_warnings():
    caught: list[dict[str, str]] = []
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        yield caught
        for w in rec:
            text = str(w.message)
            caught.append(
                {
                    "category": w.category.__name__,
                    "message": text,
                    "numeric": str(is_numeric_warning(text)),
                }
            )


@dataclass
class SeedRun:
    seed: int
    ok_auto: bool = False
    fail_reasons: list[str] = field(default_factory=list)
    generator_device: str | None = None
    pipe_id: str | None = None
    requested_steps: int = 8
    scheduler_timesteps: int | None = None
    callback_count: int = 0
    infer_seconds: float | None = None
    mem_peak_bytes: int | str | None = None
    initial_latent: dict[str, Any] = field(default_factory=dict)
    unet_first_out: dict[str, Any] = field(default_factory=dict)
    latent_after_step0: dict[str, Any] = field(default_factory=dict)
    latent_before_vae: dict[str, Any] = field(default_factory=dict)
    vae_decode_out: dict[str, Any] = field(default_factory=dict)
    image: dict[str, Any] = field(default_factory=dict)
    warnings: list[dict[str, str]] = field(default_factory=list)
    numeric_warnings: list[dict[str, str]] = field(default_factory=list)


@dataclass
class ModeResult:
    mode: str
    description: str
    ok_auto: bool = False
    skipped: bool = False
    oom: bool = False
    error: str | None = None
    load_seconds: float | None = None
    mem_after_load: int | str | None = None
    mem_end: int | str | None = None
    pipe_id: str | None = None
    pipeline_reused: bool | None = None
    earliest_nonfinite_stage: str | None = None
    seed_runs: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    await_human_vision: bool = False


def dtype_of(name: str, torch: Any) -> Any:
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def load_pipe(torch: Any, checkpoint: Path, config: Path, compute_dtype: Any, device: Any):
    from diffusers import StableDiffusionXLPipeline

    pipe = StableDiffusionXLPipeline.from_single_file(
        str(checkpoint),
        config=str(config),
        torch_dtype=compute_dtype,
        local_files_only=True,
        use_safetensors=True,
    )
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe


def apply_vae_dtype(pipe: Any, vae_dtype: Any, device: Any) -> None:
    pipe.vae.to(device=device, dtype=vae_dtype)
    # SDXL often needs float VAE for decode stability
    if hasattr(pipe.vae, "config"):
        # keep default; behavior experiment only
        pass


def prepare_initial_latents(pipe: Any, torch: Any, device: Any, dtype: Any, generator: Any):
    """Return unscaled Gaussian noise; pipeline.prepare_latents will apply init_noise_sigma once."""
    batch = 1
    h = SMOKE["height"] // pipe.vae_scale_factor
    w = SMOKE["width"] // pipe.vae_scale_factor
    channels = pipe.unet.config.in_channels
    shape = (batch, channels, h, w)
    latents = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    return latents


def initial_latent_stats(pipe: Any, raw_latents: Any) -> dict[str, Any]:
    """Stats on the noise the UNet will actually see (after init_noise_sigma)."""
    scaled = raw_latents * pipe.scheduler.init_noise_sigma
    return tensor_stats(scaled)


def run_one_seed(
    torch: Any,
    pipe: Any,
    device: Any,
    seed: int,
    compute_dtype: Any,
    out_dir: Path,
    mode: str,
) -> SeedRun:
    run = SeedRun(seed=seed, requested_steps=int(SMOKE["steps"]), pipe_id=hex(id(pipe)))
    generator = torch.Generator(device=device).manual_seed(seed)
    run.generator_device = str(generator.device)

    # Fresh latents every call (unscaled; pipe scales once)
    init = prepare_initial_latents(pipe, torch, device, compute_dtype, generator)
    run.initial_latent = initial_latent_stats(pipe, init)

    unet_first: dict[str, Any] = {"captured": False}
    vae_out: dict[str, Any] = {"captured": False}
    step_latents: dict[int, Any] = {}
    callback_count = {"n": 0}
    last_latents = {"t": None}

    orig_unet = pipe.unet.forward
    orig_vae_decode = pipe.vae.decode

    def unet_forward(*args, **kwargs):
        out = orig_unet(*args, **kwargs)
        if not unet_first["captured"]:
            sample = out.sample if hasattr(out, "sample") else out[0] if isinstance(out, tuple) else out
            unet_first["stats"] = tensor_stats(sample)
            unet_first["captured"] = True
        return out

    def vae_decode(*args, **kwargs):
        out = orig_vae_decode(*args, **kwargs)
        sample = out.sample if hasattr(out, "sample") else out
        if not vae_out["captured"]:
            vae_out["stats"] = tensor_stats(sample)
            vae_out["captured"] = True
        return out

    def on_step_end(p, i, t, kw):
        callback_count["n"] += 1
        lat = kw.get("latents")
        last_latents["t"] = lat
        if i not in step_latents and lat is not None:
            step_latents[i] = tensor_stats(lat)
        return kw

    pipe.unet.forward = unet_forward  # type: ignore[method-assign]
    pipe.vae.decode = vae_decode  # type: ignore[method-assign]

    reset_peak(torch)
    numeric_warns: list[dict[str, str]] = []
    all_warns: list[dict[str, str]] = []

    try:
        # timesteps known after set_timesteps; also inspect after call via scheduler
        sync(torch, device)
        t0 = time.perf_counter()
        with capture_warnings() as caught:
            result = pipe(
                prompt=SMOKE["prompt"],
                negative_prompt=SMOKE["negative_prompt"],
                width=SMOKE["width"],
                height=SMOKE["height"],
                num_inference_steps=SMOKE["steps"],
                guidance_scale=SMOKE["guidance_scale"],
                generator=generator,
                latents=init,
                callback_on_step_end=on_step_end,
                callback_on_step_end_tensor_inputs=["latents"],
            )
            all_warns.extend(caught)
        sync(torch, device)
        run.infer_seconds = time.perf_counter() - t0
        run.mem_peak_bytes = mem_peak(torch)

        # scheduler timesteps
        ts = getattr(pipe.scheduler, "timesteps", None)
        if ts is not None:
            run.scheduler_timesteps = int(len(ts))
        run.callback_count = int(callback_count["n"])

        run.unet_first_out = unet_first.get("stats") or {"captured": False}
        if 0 in step_latents:
            run.latent_after_step0 = step_latents[0]
        if last_latents["t"] is not None:
            run.latent_before_vae = tensor_stats(last_latents["t"])
        run.vae_decode_out = vae_out.get("stats") or {"captured": False}

        img = result.images[0]
        path = out_dir / f"m21b_{mode}_seed{seed}.png"
        img.save(path)
        run.image = image_stats(path)

        for w in all_warns:
            # dedupe-ish
            run.warnings.append(w)
            if w.get("numeric") == "True" or is_numeric_warning(w.get("message", "")):
                numeric_warns.append(w)
        run.numeric_warnings = numeric_warns

    finally:
        pipe.unet.forward = orig_unet  # type: ignore[method-assign]
        pipe.vae.decode = orig_vae_decode  # type: ignore[method-assign]

    # Auto checks for this seed
    reasons: list[str] = []
    if not run.initial_latent.get("all_finite", False):
        reasons.append("initial_latent non-finite")
    if isinstance(run.unet_first_out, dict) and run.unet_first_out.get("all_finite") is False:
        reasons.append("unet_first_out non-finite")
    if run.latent_before_vae and run.latent_before_vae.get("all_finite") is False:
        reasons.append("latent_before_vae non-finite")
    if isinstance(run.vae_decode_out, dict) and run.vae_decode_out.get("all_finite") is False:
        reasons.append("vae_decode_out non-finite")
    if run.scheduler_timesteps is None:
        reasons.append("scheduler_timesteps missing")
    elif run.callback_count != run.scheduler_timesteps:
        reasons.append(
            f"callback_count ({run.callback_count}) != scheduler_timesteps ({run.scheduler_timesteps})"
        )
    notes: list[str] = []
    if run.scheduler_timesteps is not None and run.scheduler_timesteps != run.requested_steps:
        notes.append(
            f"NOTE: scheduler_timesteps={run.scheduler_timesteps} != requested_steps={run.requested_steps}"
        )
    if run.image.get("is_constant_like"):
        reasons.append("image constant-like (std~0)")
    if (run.image.get("overall_std") or 0) < 1.0:
        reasons.append(f"image overall_std too small: {run.image.get('overall_std')}")
    if numeric_warns:
        reasons.append(f"numeric warnings: {len(numeric_warns)}")

    run.fail_reasons = notes + reasons
    run.ok_auto = len(reasons) == 0
    return run


def earliest_nonfinite(seed_runs: list[SeedRun]) -> str | None:
    order = (
        ("initial_latent", "initial_latent"),
        ("unet_first_out", "unet_first_out"),
        ("latent_after_step0", "latent_after_step0"),
        ("latent_before_vae", "latent_before_vae"),
        ("vae_decode_out", "vae_decode_out"),
    )
    for run in seed_runs:
        for stage, attr in order:
            stats = getattr(run, attr) or {}
            if isinstance(stats, dict) and stats.get("all_finite") is False:
                return stage
        if run.numeric_warnings:
            return "numeric_warning_during_infer"
    return None


def evaluate_mode(mode: str, runs: list[SeedRun], pipe_ids: list[str]) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if len(runs) != 2:
        reasons.append("expected 2 seed runs")
        return False, reasons
    r0, r1 = runs
    if r0.initial_latent.get("sha256") == r1.initial_latent.get("sha256"):
        reasons.append("initial latent SHA identical across seeds")
    if r0.image.get("sha256") and r0.image.get("sha256") == r1.image.get("sha256"):
        reasons.append("final PNG SHA identical across seeds")
    # pixel diff
    try:
        import numpy as np
        from PIL import Image

        a = np.asarray(Image.open(r0.image["path"]))
        b = np.asarray(Image.open(r1.image["path"]))
        if abs(int(a.astype("int16").sum()) - int(b.astype("int16").sum())) == 0 and (a == b).all():
            reasons.append("pixel arrays identical across seeds")
    except Exception as exc:
        reasons.append(f"pixel compare failed: {exc}")

    if len(set(pipe_ids)) != 1:
        reasons.append("pipeline object not reused across seeds")
    for r in runs:
        hard = [x for x in r.fail_reasons if not x.startswith("NOTE:")]
        if hard:
            reasons.append(f"seed{r.seed}: " + "; ".join(hard))
    return len(reasons) == 0, reasons


def run_mode(
    torch: Any,
    mode: str,
    description: str,
    compute_name: str,
    vae_name: str | None,
    checkpoint: Path,
    config: Path,
    out_dir: Path,
) -> ModeResult:
    result = ModeResult(mode=mode, description=description)
    device = torch.device("cuda:0")
    compute_dtype = dtype_of(compute_name, torch)
    vae_dtype = dtype_of(vae_name, torch) if vae_name else compute_dtype

    try:
        sync(torch, device)
        t0 = time.perf_counter()
        pipe = load_pipe(torch, checkpoint, config, compute_dtype, device)
        if vae_name and vae_name != compute_name:
            apply_vae_dtype(pipe, vae_dtype, device)
        sync(torch, device)
        result.load_seconds = time.perf_counter() - t0
        result.mem_after_load = mem_alloc(torch)
        result.pipe_id = hex(id(pipe))

        seed_runs: list[SeedRun] = []
        pipe_ids: list[str] = []
        for seed in SMOKE["seeds"]:
            print(f"[M2.1b] mode={mode} seed={seed}", flush=True)
            # new generator + new latents inside run_one_seed
            one = run_one_seed(
                torch, pipe, device, seed, compute_dtype, out_dir, mode
            )
            seed_runs.append(one)
            pipe_ids.append(one.pipe_id or "")
            result.seed_runs.append(asdict(one))

        result.pipeline_reused = len(set(pipe_ids)) == 1
        ok, reasons = evaluate_mode(mode, seed_runs, pipe_ids)
        result.ok_auto = ok
        result.notes.extend(reasons)
        result.earliest_nonfinite_stage = earliest_nonfinite(seed_runs)
        result.await_human_vision = ok
        result.mem_end = mem_alloc(torch)

        # free before next mode
        del pipe
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        return result

    except torch.cuda.OutOfMemoryError as exc:
        result.oom = True
        result.error = f"OOM: {exc}"
        result.notes.append(result.error)
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        return result
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        if "out of memory" in msg.lower():
            result.oom = True
        result.error = msg
        result.notes.append(msg)
        result.notes.append(traceback.format_exc()[-2000:])
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
        return result


def write_reports(payload: dict[str, Any], out_dir: Path) -> None:
    (out_dir / "report.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines: list[str] = ["# M2.1b ROCm SDXL Numeric Report", ""]
    lines.append(f"- success_any: **{payload.get('success_any')}**")
    lines.append(f"- recommended_mode: `{payload.get('recommended_mode')}`")
    lines.append(f"- enter_m22: **{payload.get('enter_m22')}**")
    lines.append("")
    for m in payload.get("modes", []):
        lines.append(f"## Mode {m['mode']}: {m['description']}")
        lines.append(f"- ok_auto: `{m['ok_auto']}` oom: `{m['oom']}`")
        lines.append(f"- load_s: `{m.get('load_seconds')}` reused: `{m.get('pipeline_reused')}`")
        lines.append(f"- earliest_nonfinite: `{m.get('earliest_nonfinite_stage')}`")
        lines.append(f"- error: `{m.get('error')}`")
        for n in m.get("notes") or []:
            lines.append(f"- note: {n}")
        for sr in m.get("seed_runs") or []:
            lines.append(
                f"- seed {sr['seed']}: callback={sr.get('callback_count')} "
                f"timesteps={sr.get('scheduler_timesteps')} "
                f"infer_s={sr.get('infer_seconds')} "
                f"img_sha={(sr.get('image') or {}).get('sha256', '')[:16]}"
            )
        lines.append("")
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    ap.add_argument("--config-dir", type=Path, default=DEFAULT_CONFIG)
    ap.add_argument("--out-dir", type=Path, default=Path("logs/m21b_amd_diffusers_numeric"))
    ap.add_argument(
        "--modes",
        default="A,B,C1,C2",
        help="Comma-separated subset of A,B,C1,C2",
    )
    ap.add_argument(
        "--merge-report",
        type=Path,
        default=None,
        help="Optional existing report.json to merge mode results into",
    )
    args = ap.parse_args()
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    import torch

    if not torch.cuda.is_available():
        print("No GPU", file=sys.stderr)
        return 2

    env = {
        "torch": torch.__version__,
        "hip": getattr(torch.version, "hip", None),
        "device_name": torch.cuda.get_device_name(0),
        "python": sys.executable,
    }
    print("[M2.1b] env", env, flush=True)

    all_matrix = [
        ("A", "full pipeline bfloat16", "bfloat16", None),
        ("B", "full pipeline float32", "float32", None),
        ("C1", "UNet/TE float16 + VAE float32", "float16", "float32"),
        ("C2", "UNet/TE bfloat16 + VAE float32", "bfloat16", "float32"),
    ]
    wanted = {x.strip().upper() for x in str(args.modes).split(",") if x.strip()}
    matrix = [row for row in all_matrix if row[0] in wanted]

    modes: list[ModeResult] = []
    float32_invalid_stop = False

    for mode, desc, compute, vae in matrix:
        if float32_invalid_stop and mode.startswith("C"):
            mr = ModeResult(
                mode=mode,
                description=desc,
                skipped=True,
                notes=["skipped: float32 already produced invalid images (stop rule)"],
            )
            modes.append(mr)
            continue
        print(f"[M2.1b] ===== starting mode {mode} =====", flush=True)
        mr = run_mode(
            torch,
            mode,
            desc,
            compute,
            vae,
            args.checkpoint,
            args.config_dir,
            out_dir,
        )
        modes.append(mr)
        if mode == "B" and (not mr.ok_auto) and (not mr.oom):
            if mr.earliest_nonfinite_stage or any(
                "non-finite" in n or "identical" in n or "numeric warnings" in n
                for n in (mr.notes or [])
            ):
                float32_invalid_stop = True
                mr.notes.append("STOP RULE: float32 invalid -> skip further dtype tuning")

    if args.merge_report and args.merge_report.is_file():
        prev = json.loads(args.merge_report.read_text(encoding="utf-8"))
        by_mode = {m["mode"]: m for m in prev.get("modes", [])}
        for m in modes:
            by_mode[m.mode] = asdict(m)
        modes_payload = [by_mode[k] for k in ("A", "B", "C1", "C2") if k in by_mode]
    else:
        modes_payload = [asdict(m) for m in modes]

    ok_modes = [m for m in modes_payload if m.get("ok_auto")]
    oom_any = any(m.get("oom") for m in modes_payload)

    recommended = None
    for pref in ("A", "C2", "C1", "B"):
        hit = next((m for m in ok_modes if m.get("mode") == pref), None)
        if hit:
            recommended = hit.get("mode")
            break

    payload = {
        "milestone": "M2.1b",
        "started_or_finished_at": utc_now(),
        "environment": env,
        "smoke_params": SMOKE,
        "checkpoint": str(args.checkpoint),
        "config_dir": str(args.config_dir),
        "modes": modes_payload,
        "success_any": bool(ok_modes),
        "recommended_mode": recommended,
        "enter_m22": False,
        "oom_any": oom_any,
        "notes": [
            "Auto-pass modes still await_human_vision=true before M2.2.",
            "Numeric warnings fail; other warnings recorded only.",
        ],
    }
    write_reports(payload, out_dir)
    print(json.dumps({
        "success_any": payload["success_any"],
        "recommended_mode": recommended,
        "oom_any": payload["oom_any"],
        "modes": {
            m.get("mode"): {"ok": m.get("ok_auto"), "oom": m.get("oom"), "err": m.get("error")}
            for m in modes_payload
        },
    }, ensure_ascii=False, indent=2))
    return 0 if ok_modes else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise SystemExit(99)
