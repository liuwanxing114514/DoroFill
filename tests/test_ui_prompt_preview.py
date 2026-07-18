"""M2.5：Prompt Preview / Snapshot 状态机与生成前确认流程。"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import patch

from PIL import Image

from dorofill.backends.base import (
    TASK_TEXT_TO_IMAGE,
    BackendGenerateRequest,
    BackendSupport,
)
from dorofill.generation import GenerateRequest, GenerationService
from dorofill.models import CharacterPackage
from dorofill.prompt import BuiltPrompt, PromptBuilder
from dorofill.registry import CharacterRegistry
from dorofill.runtime.router import BackendRouter
from dorofill.ui_prompt_preview import (
    ERROR_NO_PREVIEW,
    ERROR_STALE_PREVIEW,
    PromptPreviewState,
    build_preview_fingerprint,
    build_prompt_override_from_final_text,
    can_generate_from_preview,
    create_prompt_preview_snapshot,
    format_preview_metadata_line,
    mark_preview_stale_if_needed,
    prompt_preview_status_label,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CHARACTERS_ROOT = REPO_ROOT / "characters"


class RecordingBackend:
    backend_id = "recording"

    def __init__(self) -> None:
        self.generate_calls: list[BackendGenerateRequest] = []

    def is_healthy(self) -> bool:
        return True

    def supports(
        self, character: CharacterPackage, task: str
    ) -> BackendSupport:
        return BackendSupport(
            task == TASK_TEXT_TO_IMAGE,
            self.backend_id,
            reasons=() if task == TASK_TEXT_TO_IMAGE else ("unsupported task",),
        )

    def generate(self, request: BackendGenerateRequest) -> Image.Image:
        self.generate_calls.append(request)
        return Image.new("RGB", (request.width, request.height), color=(9, 8, 7))


def _service(**kwargs: object) -> GenerationService:
    registry = CharacterRegistry()
    registry.load(CHARACTERS_ROOT)
    return GenerationService(registry, **kwargs)  # type: ignore[arg-type]


def _with_recording(service: GenerationService) -> RecordingBackend:
    backend = RecordingBackend()
    service.local_backend = backend
    service.router = BackendRouter(backend, service.cloud_backend)
    return backend


def _form(
    *,
    user_input: str = "办公室摸鱼",
    emotion: str | None = "开心",
    action: str | None = "上班",
    seed: int = 42,
    aspect_ratio: str = "1:1",
    steps: int = 28,
    guidance_scale: float = 6.5,
    lora_weight: float = 1.0,
    character_id: str = "doro",
) -> dict[str, Any]:
    return {
        "character_id": character_id,
        "user_input": user_input,
        "emotion": emotion,
        "action": action,
        "seed": seed,
        "aspect_ratio": aspect_ratio,
        "steps": steps,
        "guidance_scale": guidance_scale,
        "lora_weight": lora_weight,
        "width": 1024,
        "height": 1024,
    }


def _fingerprint(form: dict[str, Any]) -> str:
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


def _preview(
    service: GenerationService, form: dict[str, Any]
) -> tuple[PromptPreviewState, Any, BuiltPrompt]:
    """模拟 UI「预览提示词」：只 build_prompt，不 generate。"""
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
        fingerprint=_fingerprint(form),
        trigger=character.model.trigger_token,
        lora_weight=form["lora_weight"],
        seed=form["seed"],
        width=form["width"],
        height=form["height"],
        steps=form["steps"],
        guidance_scale=form["guidance_scale"],
    )
    return PromptPreviewState.PREVIEWED, snapshot, built


def test_status_labels() -> None:
    assert prompt_preview_status_label(PromptPreviewState.NONE) == "未预览"
    assert prompt_preview_status_label(PromptPreviewState.PREVIEWED) == "已预览，待生成"
    assert (
        prompt_preview_status_label(PromptPreviewState.STALE)
        == "参数已变更，请重新预览"
    )


def test_preview_builds_prompt_without_generate() -> None:
    service = _service(mock_force=True)
    backend = _with_recording(service)

    form = _form()
    state, snapshot, built = _preview(service, form)

    assert state is PromptPreviewState.PREVIEWED
    assert built.positive
    assert built.negative
    assert "drx_doro" in built.positive
    assert snapshot.positive == built.positive
    assert snapshot.negative == built.negative
    assert backend.generate_calls == []
    # 预览路径不触达 service.generate
    with patch.object(service, "generate", wraps=service.generate) as gen:
        _preview(service, form)
        gen.assert_not_called()
    assert backend.generate_calls == []


def test_generate_rejected_without_preview() -> None:
    service = _service(mock_force=True)
    backend = _with_recording(service)

    form = _form()
    ok, err = can_generate_from_preview(
        PromptPreviewState.NONE, None, _fingerprint(form)
    )
    assert not ok
    assert ERROR_NO_PREVIEW in err
    assert backend.generate_calls == []


def test_previewed_generate_uses_prompt_override() -> None:
    service = _service(mock=False, mock_force=False)
    backend = _with_recording(service)

    form = _form()
    state, snapshot, built = _preview(service, form)
    assert state is PromptPreviewState.PREVIEWED

    final_pos = built.positive + ", edited_by_user"
    final_neg = built.negative + ", also_edited"
    ok, err = can_generate_from_preview(state, snapshot, _fingerprint(form))
    assert ok and err == ""

    override = build_prompt_override_from_final_text(
        positive=final_pos, negative=final_neg, snapshot=snapshot
    )
    with patch.object(
        service, "build_prompt", wraps=service.build_prompt
    ) as build_spy:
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
        build_spy.assert_not_called()

    assert result.ok
    assert len(backend.generate_calls) == 1
    received = backend.generate_calls[0].prompt
    assert received.positive == final_pos
    assert received.negative == final_neg


def test_edit_final_prompt_keeps_previewed() -> None:
    form = _form()
    service = _service(mock_force=True)
    state, snapshot, built = _preview(service, form)
    # 仅改 Final 文本：指纹不变，状态保持 PREVIEWED
    edited_pos = built.positive + ", tweak"
    edited_neg = "custom negative"
    new_state = mark_preview_stale_if_needed(
        state, snapshot, _fingerprint(form)
    )
    assert new_state is PromptPreviewState.PREVIEWED
    ok, _ = can_generate_from_preview(new_state, snapshot, _fingerprint(form))
    assert ok
    override = build_prompt_override_from_final_text(
        positive=edited_pos, negative=edited_neg, snapshot=snapshot
    )
    assert override.positive == edited_pos
    assert override.negative == edited_neg


def test_key_field_change_marks_stale_and_blocks_generate() -> None:
    service = _service(mock=False, mock_force=False)
    backend = _with_recording(service)

    form = _form()
    state, snapshot, built = _preview(service, form)
    # STALE 时保留 Final 文本内容（模拟 UI 不清空）
    kept_positive = built.positive
    kept_negative = built.negative

    form_changed = {**form, "user_input": "完全不同的场景"}
    new_state = mark_preview_stale_if_needed(
        state, snapshot, _fingerprint(form_changed)
    )
    assert new_state is PromptPreviewState.STALE
    assert kept_positive == built.positive
    assert kept_negative == built.negative

    ok, err = can_generate_from_preview(
        new_state, snapshot, _fingerprint(form_changed)
    )
    assert not ok
    assert ERROR_STALE_PREVIEW in err
    assert backend.generate_calls == []


def test_repreview_restores_previewed_and_updates_fingerprint() -> None:
    service = _service(mock_force=True)
    form = _form()
    _, snap1, _ = _preview(service, form)

    form2 = {**form, "seed": 99, "lora_weight": 0.7}
    state2, snap2, built2 = _preview(service, form2)
    assert state2 is PromptPreviewState.PREVIEWED
    assert snap2.fingerprint != snap1.fingerprint
    assert snap2.fingerprint == _fingerprint(form2)
    assert snap2.seed == 99
    assert snap2.lora_weight == 0.7
    assert built2.positive
    ok, _ = can_generate_from_preview(state2, snap2, _fingerprint(form2))
    assert ok


def test_fingerprint_stable_and_sensitive() -> None:
    form = _form()
    a = _fingerprint(form)
    b = _fingerprint(form)
    assert a == b
    assert _fingerprint({**form, "steps": 30}) != a
    assert _fingerprint({**form, "guidance_scale": 7.0}) != a
    assert _fingerprint({**form, "aspect_ratio": "16:9", "width": 1344, "height": 768}) != a


def test_metadata_line_contains_fields() -> None:
    service = _service(mock_force=True)
    _, snapshot, _ = _preview(service, _form())
    line = format_preview_metadata_line(snapshot)
    assert "trigger=drx_doro" in line
    assert "LoRA=1" in line
    assert "seed=42" in line
    assert "1024×1024" in line
    assert "steps=28" in line
    assert "CFG=6.5" in line


def test_prompt_override_reaches_local_diffusers_backend() -> None:
    """prompt_override 原样送达本地 Diffusers 槽位，不重建 PromptBuilder。"""
    override = BuiltPrompt(
        positive="shared positive override",
        negative="shared negative override",
        character_id="doro",
        explanation="override",
    )
    service = _service(mock_force=True)
    with patch.object(service, "build_prompt") as build_spy:
        result = service.generate(
            GenerateRequest(
                character_id="doro",
                user_input="should not rebuild",
                seed=1,
                prompt_override=override,
            )
        )
        build_spy.assert_not_called()
    assert result.prompt.positive == override.positive
    assert result.prompt.negative == override.negative

    service = _service(mock=False, mock_force=False)
    backend = _with_recording(service)
    with patch.object(service, "build_prompt") as build_spy:
        result = service.generate(
            GenerateRequest(
                character_id="doro",
                user_input="ignored",
                seed=2,
                prompt_override=override,
            )
        )
        build_spy.assert_not_called()
    assert result.ok
    assert backend.generate_calls[0].prompt.positive == "shared positive override"
    assert backend.generate_calls[0].prompt.negative == "shared negative override"


def test_preview_uses_prompt_builder() -> None:
    service = _service(mock_force=True)
    form = _form()
    with patch.object(
        PromptBuilder, "build", wraps=PromptBuilder.build
    ) as builder:
        _, snapshot, built = _preview(service, form)
        assert builder.called
    assert snapshot.positive == built.positive


def test_snapshot_carries_matched_hits_defaults() -> None:
    service = _service(mock_force=True)
    form = _form(
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action="无指定动作",
    )
    _, snapshot, built = _preview(service, form)
    assert snapshot.matched_hits == built.matched_hits
    assert snapshot.template_tags == built.template_tags
    assert built.matched_hits
    # 旧式构造仍可用
    legacy = BuiltPrompt(positive="p", negative="n", character_id="doro")
    assert legacy.matched_hits == ()
    assert legacy.template_tags == ()


def test_first_preview_presentation_not_stale() -> None:
    """首次 Preview 后摘要即对应当前输入（无滞后一轮）。"""
    from dorofill.app import render_prompt_presentation_outputs

    service = _service(mock_force=True)
    form = _form(
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action="无指定动作",
    )
    _, snapshot, built = _preview(service, form)
    summary_md, tags_md = render_prompt_presentation_outputs(
        display_name="Doro",
        final_positive=built.positive,
        final_negative=built.negative,
        snapshot=snapshot,
    )
    assert "偷偷摸鱼" in summary_md
    assert "办公室" in tags_md
    assert "办公桌" in tags_md
    assert "电脑显示器" in tags_md


def test_consecutive_preview_presentation_not_lagged() -> None:
    """连续两次不同输入 Preview，第二次 presentation 不残留上一轮。"""
    from dorofill.app import render_prompt_presentation_outputs

    service = _service(mock_force=True)
    form_a = _form(
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action="无指定动作",
    )
    _, snap_a, built_a = _preview(service, form_a)
    summary_a, _ = render_prompt_presentation_outputs(
        display_name="Doro",
        final_positive=built_a.positive,
        final_negative=built_a.negative,
        snapshot=snap_a,
    )
    assert "偷偷摸鱼" in summary_a

    form_b = _form(
        user_input="使用电脑工作",
        emotion="开心",
        action="无指定动作",
    )
    _, snap_b, built_b = _preview(service, form_b)
    summary_b, tags_b = render_prompt_presentation_outputs(
        display_name="Doro",
        final_positive=built_b.positive,
        final_negative=built_b.negative,
        snapshot=snap_b,
    )
    assert "偷偷摸鱼" not in summary_b
    assert "偷偷摸鱼" not in tags_b
    assert "使用电脑工作" in tags_b or "电脑" in tags_b


def test_manual_positive_edit_shows_neutral_notice() -> None:
    from dorofill.app import render_prompt_presentation_outputs

    service = _service(mock_force=True)
    form = _form(
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action="无指定动作",
    )
    _, snapshot, built = _preview(service, form)
    summary_md, _ = render_prompt_presentation_outputs(
        display_name="Doro",
        final_positive=built.positive + ", custom_edit",
        final_negative=built.negative,
        snapshot=snapshot,
    )
    assert "手动修改" in summary_md
    assert "override" not in summary_md.casefold()


def test_presentation_exception_falls_back_generate_still_ok() -> None:
    """presentation 异常不影响生成链路。"""
    from dorofill import app as app_mod

    service = _service(mock=False, mock_force=False)
    backend = _with_recording(service)
    form = _form(
        user_input="办公室里偷偷摸鱼",
        emotion="开心",
        action="无指定动作",
    )
    state, snapshot, built = _preview(service, form)

    with patch.object(
        app_mod,
        "build_prompt_presentation",
        side_effect=RuntimeError("presentation boom"),
    ):
        summary_md, tags_md = app_mod.render_prompt_presentation_outputs(
            display_name="Doro",
            final_positive=built.positive,
            final_negative=built.negative,
            snapshot=snapshot,
        )
    assert "暂时不可用" in summary_md

    override = build_prompt_override_from_final_text(
        positive=built.positive,
        negative=built.negative,
        snapshot=snapshot,
    )
    ok, _ = can_generate_from_preview(state, snapshot, _fingerprint(form))
    assert ok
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
    assert result.ok
    assert len(backend.generate_calls) == 1
    assert backend.generate_calls[0].prompt.positive == built.positive
    assert tags_md  # fallback tags markdown still returned
