"""Orchestrates light fact collection, preflight, recommendation and tests."""

from __future__ import annotations

import json
import os
from pathlib import Path

from dorofill import __version__
from dorofill.hardware.diagnostics import diagnostic_json
from dorofill.hardware.models import AssetFact, HardwareReport, RuntimeFact
from dorofill.hardware.preflight import evaluate_candidates
from dorofill.hardware.probe import (
    collect_gpus,
    collect_memory,
    collect_os,
    collect_torch_runtimes,
    collect_vulkan,
    disk_free,
)
from dorofill.models import CharacterPackage
from dorofill.runtime.local_capability import LocalCapabilityChecker


class HardwareEnvironmentService:
    def __init__(
        self,
        *,
        install_root: Path,
        model_root: Path,
        compatibility_path: Path,
        checker: LocalCapabilityChecker,
    ) -> None:
        self.install_root, self.model_root = Path(install_root), Path(model_root)
        self.compatibility_path = Path(compatibility_path)
        self.checker = checker
        self.last_report: HardwareReport | None = None
        self.last_success_backend: str | None = None

    def _compatibility(self) -> dict[str, bool]:
        try:
            raw = json.loads(self.compatibility_path.read_text(encoding="utf-8"))
            return {
                f"{x['device_series']}|{x['backend']}".lower(): x.get("validation_status")
                == "verified"
                for x in raw.get("records", [])
            }
        except Exception:  # noqa: BLE001
            return {}

    def detect(self, character: CharacterPackage) -> HardwareReport:
        os_fact = collect_os()
        gpus, errors = collect_gpus()
        runtimes = collect_torch_runtimes() + [collect_vulkan()]
        try:
            cap = self.checker.check_character(character, require_lora_file=True)
            local_ready, local_reason = cap.ready, cap.summary()
            assets = [
                AssetFact(
                    "checkpoint",
                    cap.checkpoint_ok,
                    cap.checkpoint_ok,
                    cap.checkpoint_name,
                    None if cap.checkpoint_ok else "CHECKPOINT_MISSING",
                ),
                AssetFact(
                    "lora",
                    cap.lora_ok,
                    cap.lora_ok,
                    cap.lora_name,
                    None if cap.lora_ok else "LORA_MISSING",
                ),
            ]
            runtimes.insert(
                0,
                RuntimeFact(
                    "local_diffusers",
                    cap.healthy,
                    detail=local_reason,
                    error_code=None if cap.healthy else "DIFFUSERS_NOT_READY",
                ),
            )
        except Exception as exc:  # noqa: BLE001
            local_ready = False
            local_reason = f"Diffusers 探测异常已隔离：{type(exc).__name__}"
            errors.append({"code": "DIFFUSERS_PROBE_FAILED", "message": local_reason})
            assets = [
                AssetFact(x, False, False, error_code="PROBE_FAILED")
                for x in ("checkpoint", "lora")
            ]
        cloud = character.backends.cloud
        cloud_supported = bool(
            cloud and cloud.provider and cloud.model and cloud.lora_reference
        )
        candidates, recommendation = evaluate_candidates(
            gpus=gpus,
            runtimes=runtimes,
            local_diffusers_ready=local_ready,
            local_diffusers_reason=local_reason,
            assets_ready=all(a.present and a.valid for a in assets),
            cloud_supported=cloud_supported,
            os_support=os_fact.support_level,
            compatibility=self._compatibility(),
            last_success=self.last_success_backend,
        )
        total, available = collect_memory()
        report = HardwareReport(
            "1.0",
            __version__,
            os_fact,
            os.access(self.install_root, os.W_OK),
            total,
            available,
            disk_free(self.model_root),
            gpus,
            runtimes,
            assets,
            candidates,
            recommendation,
            errors=errors,
        )
        self.last_report = report
        return report

    def test_backend(self, backend_id: str, character: CharacterPackage) -> str:
        report = self.detect(character)
        selected = next(
            (c for c in report.candidates if c.backend_id == backend_id), None
        )
        if selected is None:
            return f"测试失败：未知后端 {backend_id}"
        if backend_id == "local_sdcpp_vulkan":
            result = (
                "Vulkan 仅完成枚举；完整 SDXL 测试需要固定 commit 构建的 "
                "sd-cli、checkpoint 与 LoRA。当前未加载模型。"
            )
        elif backend_id == "cpu_tools":
            result = "CPU 工具路径可用；不会运行 SDXL。"
        else:
            result = (
                f"{backend_id} preflight：{selected.status.value}；"
                f"{'；'.join(selected.reasons)}"
            )
        report.last_test = {
            "backend_id": backend_id,
            "status": selected.status.value,
            "result": result,
        }
        if selected.status.value == "ready":
            self.last_success_backend = backend_id
        return result

    def json(self) -> str:
        return diagnostic_json(self.last_report) if self.last_report else "{}"


def format_report(report: HardwareReport) -> tuple[str, str, str, str, str]:
    system = (
        f"{report.os.name} {report.os.version} | build={report.os.build or 'unknown'} | "
        f"{report.os.architecture} | {report.os.support_level}\n{report.os.reason}\n"
        f"安装目录可写={report.install_writable} | "
        f"内存={report.memory_available_mb or '?'} / {report.memory_total_mb or '?'} MB | "
        f"模型盘可用={report.model_disk_free_bytes or '?'} bytes"
    )
    gpus = (
        "\n".join(
            f"{g.device_id} | {g.vendor} | {g.name} | driver={g.driver or '?'} | "
            f"dedicated={g.dedicated_vram_mb or '?'} MB | "
            f"shared={g.shared_memory_mb or '?'} MB | discrete={g.discrete} | "
            f"virtual={g.virtual}"
            for g in report.gpus
        )
        or "未枚举到 GPU（检测失败不等于无 GPU）"
    )
    runtimes = "\n".join(
        f"{r.runtime_id} | {'available' if r.available else 'unavailable'} | "
        f"version={r.version or '?'} | devices={','.join(r.devices) or '-'} | "
        f"{r.detail} | code={r.error_code or '-'}"
        for r in report.runtimes
    )
    assets = "\n".join(
        f"{a.asset_id} | present={a.present} | valid={a.valid} | "
        f"file={a.basename or '-'} | code={a.error_code or '-'}"
        for a in report.assets
    )
    candidates = "\n".join(
        f"{c.backend_id} | device={c.device_id or '-'} | {c.status.value} | "
        f"support={c.support_level} | manual={c.manual_attempt_allowed} | "
        f"{'；'.join(c.reasons)} | risk={'；'.join(c.limitations) or '-'} | "
        f"code={c.error_code or '-'}"
        for c in report.candidates
    )
    rec = report.recommendation
    recommendation = (
        f"推荐：{rec.backend_id if rec else '无'} "
        f"({rec.device_id if rec and rec.device_id else '-'})\n"
        f"原因：{rec.reason if rec else '无'}\n"
        f"风险：{'；'.join(rec.risks) if rec else '无'}\n\n候选：\n{candidates}"
    )
    return system, gpus, runtimes, assets, recommendation
