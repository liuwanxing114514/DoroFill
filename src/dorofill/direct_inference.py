"""Direct local SDXL inference through the already-installed sd-scripts runtime.

This backend is intentionally narrow: it is a workstation bridge for the frozen
M4 Animagine XL 4.0 + 1500-step LoRA pair. It does not download, copy, or mutate model
files. Standalone helper; product path uses GenerationService + Diffusers.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence
from uuid import uuid4

from PIL import Image


DEFAULT_NEGATIVE_PROMPT = (
    "text, watermark, logo, signature, malformed body, extra limbs, "
    "missing legs, bad anatomy, blurry, low quality"
)
SUPPORTED_SAMPLERS = {
    "Euler a": "euler_a",
    "euler_a": "euler_a",
    "Euler": "euler",
    "euler": "euler",
}


@dataclass(frozen=True, slots=True)
class DirectInferencePaths:
    python: Path
    sd_scripts_dir: Path
    base_model: Path
    lora: Path
    output_root: Path

    @property
    def generator(self) -> Path:
        return self.sd_scripts_dir / "sdxl_gen_img.py"


@dataclass(frozen=True, slots=True)
class DirectInferenceRequest:
    prompt: str
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    seed: int = 2026071501
    width: int = 1024
    height: int = 1024
    steps: int = 28
    cfg: float = 6.5
    lora_weight: float = 0.85
    sampler: str = "Euler a"


@dataclass(frozen=True, slots=True)
class DirectInferenceResult:
    image_path: Path
    parameters_path: Path
    log_path: Path
    positive_prompt: str


Runner = Callable[..., subprocess.CompletedProcess[str]]


class DirectInferenceError(RuntimeError):
    """Raised after a failed run has been recorded on disk."""


class SdScriptsDirectBackend:
    """One-image, one-process inference adapter for the proven ROCm runtime."""

    def __init__(
        self,
        paths: DirectInferencePaths,
        *,
        trigger: str,
        base_prompt: str,
        runner: Runner = subprocess.run,
    ) -> None:
        self.paths = paths
        self.trigger = trigger.strip()
        self.base_prompt = base_prompt.strip()
        if not self.trigger or not self.base_prompt:
            raise ValueError("trigger 与 base_prompt 不能为空")
        self._runner = runner

    def preflight(self) -> None:
        required = {
            "ROCm Python": self.paths.python,
            "sd-scripts generator": self.paths.generator,
            "Animagine XL 4.0 checkpoint": self.paths.base_model,
            "Doro M1 LoRA": self.paths.lora,
        }
        missing = [f"{label}: {path}" for label, path in required.items() if not path.is_file()]
        if missing:
            raise DirectInferenceError("缺少本地推理文件：\n" + "\n".join(missing))

    def build_positive_prompt(self, user_prompt: str) -> str:
        cleaned = user_prompt.strip().strip(",")
        if not cleaned:
            raise ValueError("Prompt 不能为空")
        # The product owns the trigger protocol.  Remove user-supplied copies so
        # every request contains exactly one leading trigger.
        cleaned = re.sub(
            rf"(?i)(?<![\w]){re.escape(self.trigger)}(?![\w])\s*,?\s*",
            "",
            cleaned,
        ).strip(" ,")
        parts = [self.trigger, self.base_prompt]
        if cleaned:
            parts.append(cleaned)
        return ", ".join(parts)

    @staticmethod
    def validate(request: DirectInferenceRequest) -> None:
        if " --" in request.prompt or " --" in request.negative_prompt:
            raise ValueError("Prompt 不得包含 sd-scripts 保留参数分隔符 ' --'")
        if request.width < 512 or request.height < 512:
            raise ValueError("宽高不得小于 512")
        if request.width > 1536 or request.height > 1536:
            raise ValueError("宽高不得大于 1536")
        if request.width % 64 or request.height % 64:
            raise ValueError("宽高必须是 64 的倍数")
        if not 1 <= request.steps <= 100:
            raise ValueError("steps 必须在 1–100")
        if not 1.0 <= request.cfg <= 20.0:
            raise ValueError("CFG 必须在 1–20")
        if not 0.0 <= request.lora_weight <= 2.0:
            raise ValueError("LoRA weight 必须在 0–2")
        if not 0 <= request.seed <= 2**32 - 1:
            raise ValueError("seed 必须在 0–4294967295")
        if request.sampler not in SUPPORTED_SAMPLERS:
            raise ValueError(f"不支持的 sampler: {request.sampler}")

    def build_command(
        self,
        request: DirectInferenceRequest,
        *,
        positive_prompt: str,
        run_dir: Path,
    ) -> list[str]:
        prompt_arg = f"{positive_prompt} --n {request.negative_prompt.strip()}"
        return [
            str(self.paths.python),
            str(self.paths.generator),
            "--ckpt",
            str(self.paths.base_model),
            "--network_module",
            "networks.lora",
            "--network_weights",
            str(self.paths.lora),
            "--network_mul",
            str(request.lora_weight),
            "--prompt",
            prompt_arg,
            "--W",
            str(request.width),
            "--H",
            str(request.height),
            "--steps",
            str(request.steps),
            "--sampler",
            SUPPORTED_SAMPLERS[request.sampler],
            "--scale",
            str(request.cfg),
            "--seed",
            str(request.seed),
            "--fp16",
            "--sdpa",
            "--images_per_prompt",
            "1",
            "--batch_size",
            "1",
            "--n_iter",
            "1",
            "--outdir",
            str(run_dir),
            "--sequential_file_name",
            "--no_preview",
        ]

    def generate(self, request: DirectInferenceRequest) -> DirectInferenceResult:
        self.preflight()
        self.validate(request)
        positive = self.build_positive_prompt(request.prompt)
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S") + f"_{request.seed}_{uuid4().hex[:8]}"
        run_dir = self.paths.output_root / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        params_path = run_dir / "parameters.json"
        log_path = run_dir / "inference.log"
        command = self.build_command(request, positive_prompt=positive, run_dir=run_dir)
        record = {
            "status": "running",
            "created_at": datetime.now(timezone.utc).isoformat(),
            "request": asdict(request),
            "positive_prompt": positive,
            "trigger": self.trigger,
            "resolved_sampler": SUPPORTED_SAMPLERS[request.sampler],
            "runtime": {
                "python": str(self.paths.python),
                "sd_scripts": str(self.paths.sd_scripts_dir),
                "base_model": str(self.paths.base_model),
                "base_model_size": self.paths.base_model.stat().st_size,
                "lora": str(self.paths.lora),
                "lora_size": self.paths.lora.stat().st_size,
            },
            "command": command,
        }
        self._write_json(params_path, record)
        env = os.environ.copy()
        env.setdefault("TORCH_BLAS_PREFER_HIPBLASLT", "1")
        env.setdefault("MIOPEN_FIND_MODE", "FAST")
        try:
            completed = self._runner(
                command,
                cwd=self.paths.sd_scripts_dir,
                env=env,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
            output = completed.stdout or ""
            log_path.write_text(output, encoding="utf-8")
            if completed.returncode != 0:
                raise DirectInferenceError(
                    f"sd-scripts 推理失败（exit={completed.returncode}）；日志: {log_path}"
                )
            images = sorted(run_dir.glob("*.png"), key=lambda p: p.stat().st_mtime)
            if not images:
                raise DirectInferenceError(f"推理完成但没有 PNG；日志: {log_path}")
            image_path = images[-1]
            with Image.open(image_path) as image:
                image.verify()
            record.update(
                status="succeeded",
                completed_at=datetime.now(timezone.utc).isoformat(),
                image=str(image_path),
                image_size=image_path.stat().st_size,
                exit_code=completed.returncode,
            )
            self._write_json(params_path, record)
            return DirectInferenceResult(image_path, params_path, log_path, positive)
        except Exception as exc:
            if not log_path.exists():
                log_path.write_text(f"{type(exc).__name__}: {exc}\n", encoding="utf-8")
            record.update(
                status="failed",
                completed_at=datetime.now(timezone.utc).isoformat(),
                error=f"{type(exc).__name__}: {exc}",
            )
            self._write_json(params_path, record)
            if isinstance(exc, DirectInferenceError):
                raise
            raise DirectInferenceError(f"本地推理失败；日志: {log_path}: {exc}") from exc

    @staticmethod
    def _write_json(path: Path, payload: dict[str, object]) -> None:
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


def command_for_display(command: Sequence[str]) -> str:
    """Readable command rendering for logs/UI; execution never uses a shell."""
    return subprocess.list2cmdline(list(command))
