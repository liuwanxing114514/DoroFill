#!/usr/bin/env python3
"""Temporary M2.5 UI acceptance launcher (Prompt Preview).

Injects verified DiffusersPaths; wraps preview/generate for prompt_trace.log.
Does NOT auto-generate. Safe to delete after M2.5 UI sign-off.

  D:\\app\\envs\\llm-rocm\\Scripts\\python.exe `
    E:\\dorotool\\scripts\\run_ui_prompt_preview_acceptance.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("DIFFUSERS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

from dorofill.app import build_app  # noqa: E402
from dorofill.generation import GenerateRequest, GenerationService  # noqa: E402
from dorofill.inference.diffusers_lora import DiffusersPaths  # noqa: E402

CHECKPOINT = Path(
    r"D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors"
    r"\animagine-xl-4.0.safetensors"
)
CONFIG_DIR = Path(
    r"D:\app\models\diffusers-configs\stable-diffusion-xl-base-1.0@46216598"
)
CHARACTER_LORA = (
    REPO / "characters" / "doro" / "doro_m4_v1_rank16_step1500.safetensors"
)

OUT_DIR = REPO / "logs" / "ui_prompt_preview_acceptance"
TRACE = OUT_DIR / "prompt_trace.log"
HOST = "127.0.0.1"
PORT = 7866


def _trace(msg: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with TRACE.open("a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def _preflight() -> int:
    errors: list[str] = []
    if not CHECKPOINT.is_file():
        errors.append(f"checkpoint missing: {CHECKPOINT}")
    if not (CONFIG_DIR / "model_index.json").is_file():
        errors.append(f"config missing: {CONFIG_DIR / 'model_index.json'}")
    if not CHARACTER_LORA.is_file():
        errors.append(f"character LoRA missing: {CHARACTER_LORA}")
    if errors:
        print("FAIL preflight")
        for item in errors:
            print(" -", item)
        return 2
    print("OK preflight")
    print("  checkpoint:", CHECKPOINT)
    print("  config_dir:", CONFIG_DIR)
    print("  character_lora:", CHARACTER_LORA)
    return 0


def _install_class_trace_hooks() -> None:
    """Acceptance-only class hooks; log override; never auto-generate."""
    orig_build = GenerationService.build_prompt
    orig_generate = GenerationService.generate

    def build_prompt(self: GenerationService, request: GenerateRequest):
        built = orig_build(self, request)
        _trace(
            "PREVIEW/build_prompt "
            f"engine={self.local_engine.value} "
            f"character={request.character_id!r} "
            f"user_input={request.user_input!r}\n"
            f"  positive={built.positive!r}\n"
            f"  negative={built.negative!r}"
        )
        return built

    def generate(self: GenerationService, request: GenerateRequest):
        ov = request.prompt_override
        if ov is None:
            _trace(
                "GENERATE without prompt_override "
                f"engine={self.local_engine.value} "
                f"character={request.character_id!r}"
            )
        else:
            _trace(
                "GENERATE with prompt_override "
                f"engine={self.local_engine.value} "
                f"character={request.character_id!r}\n"
                f"  positive={ov.positive!r}\n"
                f"  negative={ov.negative!r}"
            )
        result = orig_generate(self, request)
        _trace(
            "GENERATE result "
            f"ok={result.ok} backend={result.backend!r} "
            f"error={result.error!r}\n"
            f"  result.positive={result.prompt.positive!r}\n"
            f"  result.negative={result.prompt.negative!r}"
        )
        return result

    GenerationService.build_prompt = build_prompt  # type: ignore[method-assign]
    GenerationService.generate = generate  # type: ignore[method-assign]


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if TRACE.is_file():
        TRACE.write_text("", encoding="utf-8")
    code = _preflight()
    if code != 0:
        return code

    _install_class_trace_hooks()
    paths = DiffusersPaths(checkpoint=CHECKPOINT, config_dir=CONFIG_DIR)
    _trace("building Gradio via build_app(diffusers_paths=...)")
    demo = build_app(diffusers_paths=paths)
    _trace("trace hooks installed (class-level)")

    demo.queue(default_concurrency_limit=1)

    bypass = "127.0.0.1,localhost"
    for name in ("NO_PROXY", "no_proxy"):
        current = os.environ.get(name, "")
        values = [v.strip() for v in current.split(",") if v.strip()]
        for value in bypass.split(","):
            if value not in values:
                values.append(value)
        os.environ[name] = ",".join(values)

    print(f"launching UI http://{HOST}:{PORT}")
    print("checklist:", OUT_DIR / "ACCEPTANCE.md")
    print("trace log:", TRACE)
    print("DO NOT auto-generate — wait for manual clicks")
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
                _trace(f"release_local_runtime: {info}")
            except Exception as exc:  # noqa: BLE001
                _trace(f"release_local_runtime error: {type(exc).__name__}: {exc}")
        try:
            demo.close()
        except Exception as exc:  # noqa: BLE001
            _trace(f"demo.close error: {type(exc).__name__}: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
