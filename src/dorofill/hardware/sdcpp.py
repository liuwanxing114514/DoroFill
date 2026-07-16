"""Pinned stable-diffusion.cpp Vulkan command adapter (never invokes a shell)."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

SDCPP_COMMIT = "a8a91b24cdf18a3e415d7f2a28f69b5be8a17700"
SDCPP_URL = "https://github.com/leejet/stable-diffusion.cpp"
SDCPP_LICENSE = "MIT"


@dataclass(frozen=True, slots=True)
class SdCppRequest:
    executable: Path
    checkpoint: Path
    lora_dir: Path
    output: Path
    prompt: str
    negative_prompt: str
    seed: int
    steps: int = 28
    cfg: float = 6.5
    width: int = 1024
    height: int = 1024
    lora_name: str = "doro_m4_v1_rank16_step1500.safetensors"
    lora_weight: float = 0.85


def build_sd_cli_command(req: SdCppRequest) -> list[str]:
    prompt = f"<lora:{Path(req.lora_name).stem}:{req.lora_weight}>, {req.prompt}"
    return [str(req.executable), "-m", str(req.checkpoint), "--lora-model-dir", str(req.lora_dir), "-p", prompt, "-n", req.negative_prompt, "--sampling-method", "euler_a", "--steps", str(req.steps), "--cfg-scale", str(req.cfg), "-W", str(req.width), "-H", str(req.height), "--seed", str(req.seed), "-o", str(req.output)]


def run_sd_cli(req: SdCppRequest, *, timeout: int = 900) -> subprocess.CompletedProcess[str]:
    return subprocess.run(build_sd_cli_command(req), capture_output=True, text=True, timeout=timeout, check=False, shell=False)
