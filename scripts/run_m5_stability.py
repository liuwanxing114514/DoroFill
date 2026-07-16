"""M5 RX 9070 XT serial stability run for the frozen 1500-step LoRA."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import subprocess
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from dorofill.direct_inference import (
    DEFAULT_NEGATIVE_PROMPT,
    DirectInferencePaths,
    DirectInferenceRequest,
    SdScriptsDirectBackend,
)
from dorofill.model_manager.checksum import sha256_file
from dorofill.registry import CharacterRegistry

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PYTHON = Path(r"D:\app\envs\llm-rocm\Scripts\python.exe")
DEFAULT_SD_SCRIPTS = Path(r"D:\app\sd-scripts\sd-scripts-main")
DEFAULT_BASE_MODEL = Path(
    r"D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors"
    r"\animagine-xl-4.0.safetensors"
)
DEFAULT_LORA = ROOT / (
    r"data\doro\train\m4_v1_training_runs\v1_20260716_r1_frozen_retry2"
    r"\animagine_xl4_rank16_1500\doro_m4_v1_rank16_step1500.safetensors"
)
EXPECTED_LORA_SIZE = 85_439_124
EXPECTED_LORA_SHA256 = "d7366dabecc111aff074e44d264d326f9e0b5f3a79198ee93e1399d54e40c1c0"
MIB = 1024 * 1024


@dataclass(slots=True)
class RunRecord:
    index: int
    seed: int
    started_at: str
    elapsed_seconds: float
    success: bool
    image_bytes: int | None
    gpu_total_bytes: int | None
    gpu_used_before_bytes: int | None
    gpu_peak_used_bytes: int | None
    gpu_used_after_bytes: int | None
    gpu_after_delta_bytes: int | None
    gpu_metric_source: str
    oom: bool
    error: str | None


class GpuMemoryMonitor:
    """Sample Windows adapter dedicated memory; fall back to torch if unavailable."""

    def __init__(self, interval: float = 1.0) -> None:
        self.interval = interval
        self.samples: list[tuple[int, int]] = []
        self.error: str | None = None
        self.source = "windows_gpu_adapter_dedicated_bytes" if os.name == "nt" else "torch_mem_get_info"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> None:
        if os.name == "nt":
            self._sample_windows()
            return
        self._sample_torch()

    def _sample_windows(self) -> None:
        command = (
            "$ErrorActionPreference='Stop'; while($true){"
            "$s=Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage';"
            "$v=($s.CounterSamples | Measure-Object CookedValue -Sum).Sum;"
            "Write-Output ([int64]$v); Start-Sleep -Milliseconds 500}"
        )
        process: subprocess.Popen[str] | None = None
        try:
            process = subprocess.Popen(
                ["powershell.exe", "-NoProfile", "-Command", command],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert process.stdout is not None
            while not self._stop.is_set():
                line = process.stdout.readline()
                if not line:
                    if process.poll() is not None:
                        break
                    continue
                value = int(line.strip())
                self.samples.append((0, value))
        except Exception as exc:  # noqa: BLE001
            self.error = f"Windows GPU counter failed: {type(exc).__name__}: {exc}"
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()

    def _sample_torch(self) -> None:
        try:
            import torch

            if not torch.cuda.is_available():
                self.error = "torch reports no HIP/CUDA GPU"
                return
            while not self._stop.is_set():
                free, total = torch.cuda.mem_get_info()
                self.samples.append((int(free), int(total)))
                self._stop.wait(self.interval)
            free, total = torch.cuda.mem_get_info()
            self.samples.append((int(free), int(total)))
        except Exception as exc:  # noqa: BLE001
            self.error = f"{type(exc).__name__}: {exc}"

    def start(self) -> None:
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()
        deadline = time.monotonic() + 5
        while not self.samples and self.error is None and time.monotonic() < deadline:
            time.sleep(0.1)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def summary(self) -> tuple[int | None, int | None, int | None]:
        if not self.samples:
            return None, None, None
        if self.source == "windows_gpu_adapter_dedicated_bytes":
            values = [total for _free, total in self.samples]
            return values[0], max(values), values[-1]
        used = [total - free for free, total in self.samples]
        return used[0], max(used), used[-1]


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="20-run serial M5 stability test")
    p.add_argument("--runs", type=int, default=20)
    p.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    p.add_argument("--sd-scripts", type=Path, default=DEFAULT_SD_SCRIPTS)
    p.add_argument("--base-model", type=Path, default=DEFAULT_BASE_MODEL)
    p.add_argument("--lora", type=Path, default=DEFAULT_LORA)
    p.add_argument("--output", type=Path, default=ROOT / "outputs" / "m5_stability")
    p.add_argument("--seed", type=int, default=2026071601)
    p.add_argument("--prompt", default="happy expression, waving, full body, simple white background, 2d anime illustration")
    return p


def main() -> int:
    args = parser().parse_args()
    if args.runs != 20:
        raise SystemExit("M5 acceptance requires exactly --runs 20")
    if not args.lora.is_file():
        raise SystemExit(f"LoRA missing: {args.lora}")
    if args.lora.stat().st_size != EXPECTED_LORA_SIZE:
        raise SystemExit(f"LoRA size mismatch: {args.lora.stat().st_size}")
    actual_sha = sha256_file(args.lora)
    if actual_sha != EXPECTED_LORA_SHA256:
        raise SystemExit(f"LoRA SHA-256 mismatch: {actual_sha}")

    registry = CharacterRegistry()
    discovered = registry.load(ROOT / "characters")
    if discovered.errors:
        raise SystemExit("character errors: " + "; ".join(map(str, discovered.errors)))
    character = registry.get("doro")
    backend = SdScriptsDirectBackend(
        DirectInferencePaths(
            python=args.python,
            sd_scripts_dir=args.sd_scripts,
            base_model=args.base_model,
            lora=args.lora,
            output_root=args.output / "images",
        ),
        trigger=character.model.trigger_token,
        base_prompt=character.prompt.base_prompt,
    )
    backend.preflight()
    run_root = args.output / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root.mkdir(parents=True, exist_ok=False)
    records: list[RunRecord] = []
    monitor_errors: list[str] = []

    for index in range(1, 21):
        seed = args.seed + index - 1
        monitor = GpuMemoryMonitor()
        monitor.start()
        started = datetime.now(timezone.utc)
        begin = time.perf_counter()
        success = False
        image_bytes = None
        error = None
        oom = False
        try:
            result = backend.generate(
                DirectInferenceRequest(
                    prompt=args.prompt,
                    negative_prompt=DEFAULT_NEGATIVE_PROMPT,
                    seed=seed,
                    width=1024,
                    height=1024,
                    steps=28,
                    cfg=6.5,
                    lora_weight=0.85,
                    sampler="Euler a",
                )
            )
            image_bytes = result.image_path.stat().st_size
            success = True
            log_text = result.log_path.read_text(encoding="utf-8", errors="replace")
            oom = "out of memory" in log_text.lower()
        except Exception as exc:  # noqa: BLE001
            error = f"{type(exc).__name__}: {exc}"
            oom = "out of memory" in error.lower() or "oom" in error.lower()
        finally:
            elapsed = time.perf_counter() - begin
            monitor.stop()
        before, peak, after = monitor.summary()
        if monitor.error:
            monitor_errors.append(f"run {index}: {monitor.error}")
        total = None
        if monitor.source == "torch_mem_get_info" and monitor.samples:
            total = monitor.samples[-1][1]
        elif monitor.source == "windows_gpu_adapter_dedicated_bytes":
            total = 17_095_983_104
        records.append(
            RunRecord(
                index=index,
                seed=seed,
                started_at=started.isoformat(),
                elapsed_seconds=round(elapsed, 3),
                success=success,
                image_bytes=image_bytes,
                gpu_total_bytes=total,
                gpu_used_before_bytes=before,
                gpu_peak_used_bytes=peak,
                gpu_used_after_bytes=after,
                gpu_after_delta_bytes=(after - before) if before is not None and after is not None else None,
                gpu_metric_source=monitor.source,
                oom=oom,
                error=error,
            )
        )
        print(json.dumps(asdict(records[-1]), ensure_ascii=False), flush=True)

    after_values = [r.gpu_used_after_bytes for r in records if r.gpu_used_after_bytes is not None]
    sustained_growth = None
    if len(after_values) >= 10:
        sustained_growth = int(statistics.median(after_values[-5:]) - statistics.median(after_values[:5]))
    success_count = sum(r.success for r in records)
    oom_count = sum(r.oom for r in records)
    growth_limit = 256 * MIB
    passed = success_count == 20 and oom_count == 0 and (
        sustained_growth is not None and sustained_growth <= growth_limit
    )
    summary = {
        "status": "pass" if passed else "fail",
        "concurrency": 1,
        "runs": 20,
        "successes": success_count,
        "oom_count": oom_count,
        "sustained_gpu_growth_bytes": sustained_growth,
        "sustained_growth_limit_bytes": growth_limit,
        "elapsed_total_seconds": round(sum(r.elapsed_seconds for r in records), 3),
        "elapsed_mean_seconds": round(statistics.mean(r.elapsed_seconds for r in records), 3),
        "output_image_bytes": sum(r.image_bytes or 0 for r in records),
        "monitor_errors": monitor_errors,
        "lora_sha256": actual_sha,
        "records": [asdict(r) for r in records],
    }
    (run_root / "report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (run_root / "runs.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(records[0])))
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)
    print(json.dumps({k: v for k, v in summary.items() if k != "records"}, ensure_ascii=False, indent=2))
    print(f"REPORT={run_root / 'report.json'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
