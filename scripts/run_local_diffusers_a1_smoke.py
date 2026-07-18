#!/usr/bin/env python3
"""A1 GPU smoke: LocalDiffusersBackend (+ optional GenerationService inject).

Default: do NOT run from the normal test suite.
Requires A1 env (torch/diffusers/peft) and ``pydantic`` for dorofill imports.

Example:
  $env:HF_HUB_OFFLINE=1
  D:\\app\\envs\\dorofill-rocm-721-a1\\Scripts\\python.exe `
    E:\\dorotool\\scripts\\run_local_diffusers_a1_smoke.py
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("DIFFUSERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dorofill.backends.local_diffusers import LocalDiffusersBackend  # noqa: E402
from dorofill.generation import GenerateRequest, GenerationService  # noqa: E402
from dorofill.inference.diffusers_lora import DiffusersPaths  # noqa: E402
from dorofill.registry import CharacterRegistry  # noqa: E402
from dorofill.runtime.modes import RuntimeMode  # noqa: E402
from dorofill.runtime.router import BackendRouter  # noqa: E402

CHECKPOINT = Path(
    r"D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors"
    r"\animagine-xl-4.0.safetensors"
)
CONFIG_DIR = Path(r"D:\app\models\diffusers-configs\stable-diffusion-xl-base-1.0@46216598")
LORA_DIR = Path(
    r"E:\dorotool\data\doro\train\m4_v1_training_runs"
    r"\v1_20260716_r1_frozen_retry2\animagine_xl4_rank16_1500"
)
LORA_NAME = "doro_m4_v1_rank16_step1500.safetensors"
OUT_DIR = REPO / "logs" / "local_diffusers_backend_a1_smoke"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lora = LORA_DIR / LORA_NAME
    if not CHECKPOINT.is_file():
        print("FAIL missing checkpoint", CHECKPOINT)
        return 2
    if not (CONFIG_DIR / "model_index.json").is_file():
        print("FAIL missing config", CONFIG_DIR)
        return 2
    if not lora.is_file():
        print("FAIL missing lora", lora)
        return 2

    # Point package_dir at the directory that contains the LoRA file.
    registry = CharacterRegistry()
    discovered = registry.load(REPO / "characters")
    if discovered.errors:
        print("WARN character load:", discovered.errors)
    character = registry.get("doro")
    character.package_dir = str(LORA_DIR)

    paths = DiffusersPaths(checkpoint=CHECKPOINT, config_dir=CONFIG_DIR)
    backend = LocalDiffusersBackend(paths, require_cuda=True)
    print("is_healthy", backend.is_healthy())
    print("supports", backend.supports(character, "text_to_image").summary())

    # Prefer GenerationService inject path (no UI).
    service = GenerationService(
        registry,
        mock=False,
        mock_force=False,
        diffusers_paths=paths,
    )
    service.local_backend = backend
    service.router = BackendRouter(backend, cloud=None)
    service.set_mode(RuntimeMode.LOCAL)

    result = service.generate(
        GenerateRequest(
            character_id="doro",
            user_input="looking at viewer, simple background",
            seed=42,
            width=768,
            height=768,
            steps=8,
            guidance_scale=5.0,
            lora_weight=None,  # → character default_weight 1.0
            mode=RuntimeMode.LOCAL,
        )
    )
    report = {
        "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ok": result.ok,
        "backend": result.backend,
        "error": result.error,
        "seed": result.seed,
        "size": [result.width, result.height],
        "lora_default_weight": character.model.default_weight,
    }
    if not result.ok or result.image is None:
        (OUT_DIR / "report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("FAIL", result.error)
        backend.release()
        return 1

    out_png = OUT_DIR / "local_diffusers_a1_smoke.png"
    result.image.save(out_png)
    mem = backend.release()
    report.update(
        {
            "image": str(out_png),
            "image_bytes": out_png.stat().st_size,
            "release": mem,
            "pipeline_load_count": backend.session.pipeline_load_count,
        }
    )
    (OUT_DIR / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("image", out_png, "bytes", out_png.stat().st_size)
    print("release", mem)
    print("PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
