"""M2.6.2 Human-readable Prompt Preview 真实验收（无浏览器）。

覆盖：
- 尚未 Preview
- Preview 后未修改
- 手动修改 Positive / 只改 Negative
- 输入变化 STALE
- 重新 Preview 摘要恢复
- presentation 抛异常仍可生成
"""

from __future__ import annotations

import json
import sys
import traceback
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from dorofill.app import render_prompt_presentation_outputs  # noqa: E402
from dorofill.generation import GenerateRequest, GenerationService  # noqa: E402
from dorofill.registry import CharacterRegistry  # noqa: E402
from dorofill.runtime.router import BackendRouter  # noqa: E402
from dorofill.ui_prompt_preview import (  # noqa: E402
    PromptPreviewState,
    build_preview_fingerprint,
    build_prompt_override_from_final_text,
    can_generate_from_preview,
    create_prompt_preview_snapshot,
    mark_preview_stale_if_needed,
)
from PIL import Image  # noqa: E402

OUT_DIR = REPO / "logs" / "m262_prompt_presentation"
CHARACTERS = REPO / "characters"


class RecordingBackend:
    backend_id = "recording"

    def __init__(self) -> None:
        self.calls = []

    def is_healthy(self) -> bool:
        return True

    def supports(self, character, task: str):
        from dorofill.backends.base import TASK_TEXT_TO_IMAGE, BackendSupport

        return BackendSupport(task == TASK_TEXT_TO_IMAGE, self.backend_id, reasons=())

    def generate(self, request):
        self.calls.append(request)
        return Image.new("RGB", (request.width, request.height), color=(1, 2, 3))


def _service() -> tuple[GenerationService, RecordingBackend]:
    registry = CharacterRegistry()
    registry.load(CHARACTERS)
    service = GenerationService(registry, mock=False, mock_force=False)
    backend = RecordingBackend()
    service.local_backend = backend
    service.router = BackendRouter(backend, service.cloud_backend)
    return service, backend


def _fp(form: dict) -> str:
    return build_preview_fingerprint(
        character_id=form["character_id"],
        user_input=form["user_input"],
        emotion=form["emotion"],
        action=form["action"],
        lora_weight=form["lora_weight"],
        seed=form["seed"],
        aspect_ratio=form["aspect_ratio"],
        width=form["width"],
        height=form["height"],
        steps=form["steps"],
        guidance_scale=form["guidance_scale"],
    )


def _preview(service, form):
    character = service.registry.get(form["character_id"])
    req = GenerateRequest(
        character_id=form["character_id"],
        user_input=form["user_input"],
        emotion=form["emotion"],
        action=form["action"],
        seed=form["seed"],
        aspect_ratio=form["aspect_ratio"],
        steps=form["steps"],
        guidance_scale=form["guidance_scale"],
        lora_weight=form["lora_weight"],
    )
    built = service.build_prompt(req)
    snapshot = create_prompt_preview_snapshot(
        built=built,
        fingerprint=_fp(form),
        trigger=character.model.trigger_token,
        lora_weight=form["lora_weight"],
        seed=form["seed"],
        width=form["width"],
        height=form["height"],
        steps=form["steps"],
        guidance_scale=form["guidance_scale"],
    )
    return PromptPreviewState.PREVIEWED, snapshot, built


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {"scenarios": [], "ok": True}
    form = {
        "character_id": "doro",
        "user_input": "办公室里偷偷摸鱼",
        "emotion": "开心",
        "action": "无指定动作",
        "seed": 42,
        "aspect_ratio": "1:1",
        "steps": 28,
        "guidance_scale": 6.5,
        "lora_weight": 1.0,
        "width": 1024,
        "height": 1024,
    }

    def rec(name: str, ok: bool, detail: dict) -> None:
        report["scenarios"].append({"name": name, "ok": ok, **detail})
        if not ok:
            report["ok"] = False
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
        for k, v in detail.items():
            if k == "ok":
                continue
            text = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            print(f"  {k}: {text[:500]}")

    service, backend = _service()

    # 1) 尚未 Preview
    summary0, tags0 = render_prompt_presentation_outputs(
        display_name="Doro",
        final_positive="",
        final_negative="",
        snapshot=None,
    )
    rec(
        "尚未点击 Preview",
        "预览提示词" in summary0,
        {"summary": summary0, "tags": tags0},
    )

    # 2) Preview 后未修改
    state, snapshot, built = _preview(service, form)
    summary1, tags1 = render_prompt_presentation_outputs(
        display_name="Doro",
        final_positive=built.positive,
        final_negative=built.negative,
        snapshot=snapshot,
    )
    needles = ("办公室", "办公桌", "电脑", "偷偷摸鱼", "开心", "全身", "四足")
    ok2 = all(n in summary1 for n in needles) and all(
        n in tags1 for n in ("办公室", "办公桌", "电脑显示器", "偷偷摸鱼", "开心", "全身", "四足", "非人形")
    )
    rec(
        "Preview 后未修改",
        ok2,
        {
            "summary": summary1,
            "tags": tags1,
            "positive": built.positive,
            "negative": built.negative,
        },
    )

    # 3) 手动修改 Positive
    summary_pos, _ = render_prompt_presentation_outputs(
        display_name="Doro",
        final_positive=built.positive + ", edited",
        final_negative=built.negative,
        snapshot=snapshot,
    )
    rec(
        "手动修改 Positive",
        "手动修改" in summary_pos and "override" not in summary_pos.casefold(),
        {"summary": summary_pos},
    )

    # 4) 只修改 Negative
    summary_neg, _ = render_prompt_presentation_outputs(
        display_name="Doro",
        final_positive=built.positive,
        final_negative=built.negative + ", edited_neg",
        snapshot=snapshot,
    )
    rec(
        "只修改 Negative",
        "手动修改" in summary_neg,
        {"summary": summary_neg},
    )

    # 5) STALE
    form_stale = {**form, "user_input": "完全不同的场景"}
    stale = mark_preview_stale_if_needed(state, snapshot, _fp(form_stale))
    can, err = can_generate_from_preview(stale, snapshot, _fp(form_stale))
    rec(
        "输入变化导致 STALE",
        stale is PromptPreviewState.STALE and (not can),
        {"state": stale.value, "error": err},
    )

    # 6) 重新 Preview
    form2 = {**form, "user_input": "使用电脑工作"}
    state2, snap2, built2 = _preview(service, form2)
    summary2, tags2 = render_prompt_presentation_outputs(
        display_name="Doro",
        final_positive=built2.positive,
        final_negative=built2.negative,
        snapshot=snap2,
    )
    rec(
        "重新 Preview 后中文摘要恢复",
        "偷偷摸鱼" not in summary2
        and ("使用电脑工作" in tags2 or "电脑" in tags2)
        and state2 is PromptPreviewState.PREVIEWED,
        {"summary": summary2, "tags": tags2},
    )

    # 7) presentation 抛异常仍可生成
    from dorofill import app as app_mod

    with patch.object(
        app_mod, "build_prompt_presentation", side_effect=RuntimeError("boom")
    ):
        fb_summary, _ = app_mod.render_prompt_presentation_outputs(
            display_name="Doro",
            final_positive=built.positive,
            final_negative=built.negative,
            snapshot=snapshot,
        )
    override = build_prompt_override_from_final_text(
        positive=built.positive,
        negative=built.negative,
        snapshot=snapshot,
    )
    ok_gen, _ = can_generate_from_preview(state, snapshot, _fp(form))
    result = service.generate(
        GenerateRequest(
            character_id=form["character_id"],
            user_input=form["user_input"],
            emotion=form["emotion"],
            action=form["action"],
            seed=form["seed"],
            aspect_ratio=form["aspect_ratio"],
            steps=form["steps"],
            guidance_scale=form["guidance_scale"],
            lora_weight=form["lora_weight"],
            prompt_override=override,
        )
    )
    rec(
        "presentation 抛异常后仍可正常生成",
        "暂时不可用" in fb_summary
        and ok_gen
        and result.ok
        and backend.calls
        and backend.calls[-1].prompt.positive == built.positive,
        {
            "fallback": fb_summary,
            "generate_ok": result.ok,
            "backend_positive": backend.calls[-1].prompt.positive if backend.calls else "",
        },
    )

    # 写出日志
    (OUT_DIR / "ACCEPTANCE.md").write_text(
        "# M2.6.2 Prompt Presentation Acceptance\n\n"
        + "\n".join(
            f"- [{'x' if s['ok'] else ' '}] {s['name']}" for s in report["scenarios"]
        )
        + "\n\n## Details\n\n```json\n"
        + json.dumps(report, ensure_ascii=False, indent=2)
        + "\n```\n",
        encoding="utf-8",
    )
    (OUT_DIR / "prompt_trace.txt").write_text(
        f"user_input={form['user_input']}\n"
        f"emotion={form['emotion']}\n"
        f"action={form['action']}\n"
        f"positive={built.positive}\n"
        f"negative={built.negative}\n"
        f"summary=\n{summary1}\n"
        f"tags=\n{tags1}\n",
        encoding="utf-8",
    )
    print(f"\nWrote {OUT_DIR / 'ACCEPTANCE.md'}")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception:
        traceback.print_exc()
        raise SystemExit(2)
