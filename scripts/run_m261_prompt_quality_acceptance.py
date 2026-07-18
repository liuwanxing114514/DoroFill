#!/usr/bin/env python3
"""M2.6.1 Prompt Quality Fix 验收：固定 seed 对比 Final Prompt，可选 GPU 出图。

默认只跑 PromptBuilder（CPU）；设置 DOROFILL_RUN_A1_GPU=1 且路径齐备时再生成图。
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dorofill.prompt import PromptBuilder  # noqa: E402
from dorofill.registry import CharacterRegistry  # noqa: E402

OUT_DIR = REPO / "logs" / "m261_prompt_quality"
SEED = 42

# 修改前已知坏例（来自 M2.5 ACCEPTANCE / 问题复现）
BEFORE_POSITIVE = (
    "drx_doro, a small white quadrupedal chibi creature with fluffy pink hair, "
    "slacking off at work, happy expression, cheerful, rolling on the ground"
)
BEFORE_NEGATIVE = "text, watermark, logo, malformed body, extra limbs"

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


def _checks(positive: str, negative: str) -> dict[str, bool]:
    return {
        "has_office_interior": "office interior" in positive,
        "has_office_desk": "office desk" in positive,
        "has_computer_monitor": "computer monitor" in positive,
        "has_secretly_slacking": "secretly slacking off at work" in positive,
        "no_rolling": "rolling on the ground" not in positive,
        "neg_human_hands": "human hands" in negative,
        "neg_fingers": "fingers" in negative,
        "neg_human_arms": "human arms" in negative,
        "neg_humanoid": "humanoid" in negative,
        "neg_bipedal": "bipedal" in negative,
        "neg_extra_limbs": "extra limbs" in negative,
    }


def _try_generate(positive: str, negative: str, out_png: Path) -> dict:
    if os.environ.get("DOROFILL_RUN_A1_GPU") != "1":
        return {"skipped": True, "reason": "DOROFILL_RUN_A1_GPU!=1"}
    lora = LORA_DIR / LORA_NAME
    if not CHECKPOINT.is_file() or not (CONFIG_DIR / "model_index.json").is_file():
        return {"skipped": True, "reason": "missing checkpoint/config"}
    if not lora.is_file():
        return {"skipped": True, "reason": "missing lora"}

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("DIFFUSERS_OFFLINE", "1")

    from dorofill.backends.local_diffusers import LocalDiffusersBackend
    from dorofill.generation import GenerateRequest, GenerationService
    from dorofill.inference.diffusers_lora import DiffusersPaths
    from dorofill.runtime.modes import RuntimeMode
    from dorofill.runtime.router import BackendRouter

    registry = CharacterRegistry()
    registry.load(REPO / "characters")
    character = registry.get("doro")
    character.package_dir = str(LORA_DIR)

    paths = DiffusersPaths(checkpoint=CHECKPOINT, config_dir=CONFIG_DIR)
    backend = LocalDiffusersBackend(paths, require_cuda=True)
    service = GenerationService(
        registry,
        mock=False,
        mock_force=False,
        diffusers_paths=paths,
    )
    service.local_backend = backend
    service.router = BackendRouter(backend, cloud=None)
    service.set_mode(RuntimeMode.LOCAL)

    _ = (positive, negative)  # 与 PromptBuilder 结果一致，由 generate 再拼一次
    result = service.generate(
        GenerateRequest(
            character_id="doro",
            user_input="办公室里偷偷摸鱼",
            emotion="开心",
            action="无指定动作",
            seed=SEED,
            width=768,
            height=768,
            steps=20,
            guidance_scale=5.5,
            mode=RuntimeMode.LOCAL,
        )
    )
    info = {
        "skipped": False,
        "ok": result.ok,
        "backend": result.backend,
        "error": result.error,
        "seed": result.seed,
    }
    if result.ok and result.image is not None:
        result.image.save(out_png)
        info["image"] = str(out_png)
        info["image_bytes"] = out_png.stat().st_size
    backend.release()
    return info


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    registry = CharacterRegistry()
    registry.load(REPO / "characters")
    doro = registry.get("doro")

    built = PromptBuilder.build(
        doro,
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action="无指定动作",
    )
    checks = _checks(built.positive, built.negative)
    all_ok = all(checks.values())

    (OUT_DIR / "before_positive.txt").write_text(BEFORE_POSITIVE, encoding="utf-8")
    (OUT_DIR / "before_negative.txt").write_text(BEFORE_NEGATIVE, encoding="utf-8")
    (OUT_DIR / "after_positive.txt").write_text(built.positive, encoding="utf-8")
    (OUT_DIR / "after_negative.txt").write_text(built.negative, encoding="utf-8")
    (OUT_DIR / "prompt_trace.txt").write_text(
        "\n".join(
            [
                f"user_input=办公室里偷偷摸鱼",
                f"emotion=开心",
                f"action=无指定动作",
                f"seed={SEED}",
                f"positive={built.positive}",
                f"negative={built.negative}",
                f"explanation={built.explanation}",
            ]
        ),
        encoding="utf-8",
    )

    gen_info = _try_generate(
        built.positive, built.negative, OUT_DIR / f"after_seed{SEED}.png"
    )

    report = {
        "started_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "case": "办公室里偷偷摸鱼 / 无指定动作",
        "seed": SEED,
        "before_positive": BEFORE_POSITIVE,
        "before_negative": BEFORE_NEGATIVE,
        "after_positive": built.positive,
        "after_negative": built.negative,
        "explanation": built.explanation,
        "checks": checks,
        "prompt_ok": all_ok,
        "generation": gen_info,
        "manual_review": {
            "human_fingers_visible": "TODO_visual",
            "clear_office_elements": "TODO_visual",
        },
    }
    (OUT_DIR / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (OUT_DIR / "ACCEPTANCE.md").write_text(
        "\n".join(
            [
                "# M2.6.1 Prompt Quality Fix 验收",
                "",
                f"- 时间: {report['started_at']}",
                f"- 案例: {report['case']}",
                f"- Prompt 检查: {'PASS' if all_ok else 'FAIL'}",
                "",
                "## Before Positive",
                "",
                "```",
                BEFORE_POSITIVE,
                "```",
                "",
                "## After Positive",
                "",
                "```",
                built.positive,
                "```",
                "",
                "## After Negative",
                "",
                "```",
                built.negative,
                "```",
                "",
                "## Checks",
                "",
                *[f"- `{k}`: {v}" for k, v in checks.items()],
                "",
                f"## Generation",
                "",
                f"```json",
                json.dumps(gen_info, ensure_ascii=False, indent=2),
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print("AFTER positive:", built.positive)
    print("AFTER negative:", built.negative)
    print("checks:", checks)
    print("generation:", gen_info)
    print("PASS" if all_ok else "FAIL")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
