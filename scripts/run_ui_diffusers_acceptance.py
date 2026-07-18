#!/usr/bin/env python3
"""Temporary UI acceptance launcher: inject verified DiffusersPaths into build_app.

NOT for product defaults / CLI / env / persistence. Safe to delete after M2.4 UI sign-off.

Does NOT auto-generate images — start Gradio and follow the human checklist in
``logs/ui_diffusers_acceptance/ACCEPTANCE.md``.

Example (A1 ROCm env, display on RX 9070 XT)::

  D:\\app\\envs\\dorofill-rocm-721-a1\\Scripts\\python.exe `
    E:\\dorotool\\scripts\\run_ui_diffusers_acceptance.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

# Offline-friendly for local weights (same spirit as A1 smoke; not a product CLI).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("DIFFUSERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from dorofill.app import build_app  # noqa: E402
from dorofill.inference.diffusers_lora import DiffusersPaths  # noqa: E402

# Frozen M2.2 / A1 paths (do not change app.py defaults).
CHECKPOINT = Path(
    r"D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors"
    r"\animagine-xl-4.0.safetensors"
)
CONFIG_DIR = Path(
    r"D:\app\models\diffusers-configs\stable-diffusion-xl-base-1.0@46216598"
)

# Role package LoRA (UI resolves package_dir / model.lora_path).
CHARACTER_LORA = (
    REPO / "characters" / "doro" / "doro_m4_v1_rank16_step1500.safetensors"
)
LORA_SOURCE_HINT = Path(
    r"E:\dorotool\data\doro\train\m4_v1_training_runs"
    r"\v1_20260716_r1_frozen_retry2\animagine_xl4_rank16_1500"
    r"\doro_m4_v1_rank16_step1500.safetensors"
)

OUT_DIR = REPO / "logs" / "ui_diffusers_acceptance"
HOST = "127.0.0.1"
PORT = 7865


def _preflight() -> int:
    """Static file checks only — never call torch.cuda.is_available()."""
    errors: list[str] = []
    if not CHECKPOINT.is_file():
        errors.append(f"checkpoint missing: {CHECKPOINT}")
    index = CONFIG_DIR / "model_index.json"
    if not index.is_file():
        errors.append(f"config model_index.json missing: {index}")
    if not CHARACTER_LORA.is_file():
        errors.append(
            "character LoRA missing for UI Diffusers path:\n"
            f"  expected: {CHARACTER_LORA}\n"
            f"  copy from (M2.2 freeze):\n"
            f"    {LORA_SOURCE_HINT}\n"
            "  PowerShell:\n"
            f'    Copy-Item -LiteralPath "{LORA_SOURCE_HINT}" '
            f'-Destination "{CHARACTER_LORA}"'
        )
    if errors:
        print("FAIL preflight (static paths only; no GPU probe)")
        for item in errors:
            print(" -", item)
        return 2
    print("OK preflight")
    print("  checkpoint:", CHECKPOINT)
    print("  config_dir:", CONFIG_DIR)
    print("  character_lora:", CHARACTER_LORA)
    print("  (skipped torch.cuda.is_available)")
    return 0


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    code = _preflight()
    if code != 0:
        return code

    paths = DiffusersPaths(checkpoint=CHECKPOINT, config_dir=CONFIG_DIR)
    print("building Gradio via build_app(diffusers_paths=...)")
    print("acceptance notes:", OUT_DIR / "ACCEPTANCE.md")
    print("keep display on RX 9070 XT")

    demo = build_app(diffusers_paths=paths)
    demo.queue(default_concurrency_limit=1)

    # Gradio localhost probe vs system proxy (same as app.main).
    bypass = "127.0.0.1,localhost"
    for name in ("NO_PROXY", "no_proxy"):
        current = os.environ.get(name, "")
        values = [v.strip() for v in current.split(",") if v.strip()]
        for value in bypass.split(","):
            if value not in values:
                values.append(value)
        os.environ[name] = ",".join(values)

    print(f"launching UI http://{HOST}:{PORT}")
    print("manual steps: A–I in logs/ui_diffusers_acceptance/ACCEPTANCE.md")
    launch_kwargs = {
        "server_name": HOST,
        "server_port": PORT,
        "share": False,
        "inbrowser": True,
        "css": getattr(demo, "_dorofill_css", None),
        "favicon_path": getattr(demo, "_dorofill_favicon", None),
        "theme": getattr(demo, "_dorofill_theme", None),
    }
    try:
        demo.launch(**{k: v for k, v in launch_kwargs.items() if v is not None})
    finally:
        release = getattr(demo, "_dorofill_release_local", None)
        if callable(release):
            try:
                info = release()
                print("release_local_runtime:", info)
            except Exception as exc:  # noqa: BLE001
                print("release_local_runtime error:", type(exc).__name__, exc)
        try:
            demo.close()
        except Exception as exc:  # noqa: BLE001
            print("demo.close error:", type(exc).__name__, exc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
