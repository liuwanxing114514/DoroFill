"""Gradio 本地文生图界面（M2）。

两栏布局：左输入 / 右预览。无 BYOK、无加字导出（留待后续里程碑）。
切换角色不重启；生成失败保留全部输入；本地并发由 GenerationService 保证 = 1。
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path
from typing import Any

from dorofill.comfyui.client import ComfyUIClient
from dorofill.generation import ASPECT_RATIOS, GenerateRequest, GenerationService
from dorofill.registry import CharacterRegistry

LOGGER = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHARACTERS = REPO_ROOT / "characters"
DEFAULT_COMFY_URL = "http://127.0.0.1:8188"

# 非官方声明（产品约束；避免「官方/正版/授权」表述）
DISCLAIMER = "非官方 · 非商业粉丝实验"


def _character_choices(registry: CharacterRegistry) -> list[tuple[str, str]]:
    """Gradio Dropdown：(显示名, id)。"""
    return [
        (f"{c.display_name} ({c.id})", c.id) for c in registry.list_characters()
    ]


def _preset_choices(mapping: dict[str, str]) -> list[str]:
    return list(mapping.keys())


def build_app(
    *,
    characters_root: Path = DEFAULT_CHARACTERS,
    comfy_url: str = DEFAULT_COMFY_URL,
    mock: bool = False,
    mock_force: bool = False,
) -> Any:
    import gradio as gr

    registry = CharacterRegistry()
    result = registry.load(characters_root)
    for err in result.errors:
        LOGGER.warning("skip character: %s", err)
    if len(registry) == 0:
        raise RuntimeError(
            f"no valid characters under {characters_root}; fix character.json first"
        )

    client = ComfyUIClient(base_url=comfy_url)
    service = GenerationService(
        registry,
        client,
        workflow_root=REPO_ROOT,
        mock=mock,
        mock_force=mock_force,
    )

    choices = _character_choices(registry)
    default_id = "doro" if "doro" in registry else registry.ids()[0]
    default_character = registry.get(default_id)

    def status_text(character_id: str) -> str:
        report = service.check(character_id)
        if mock_force:
            return f"● 强制 mock（不调用 ComfyUI） | {report.summary()}"
        suffix = "；未就绪时可回退 mock" if mock else ""
        if report.healthy and report.ready:
            return f"● 本地 ComfyUI 已连接 | {report.summary()}"
        if report.healthy:
            return (
                f"● 本地 ComfyUI 已连接但资产未就绪 | {report.summary()}{suffix}"
            )
        return f"● 本地 ComfyUI 未连接 | {report.summary()}{suffix}"

    def on_character_change(character_id: str):
        pack = registry.get(character_id)
        emotions = _preset_choices(pack.presets.emotions)
        actions = _preset_choices(pack.presets.actions)
        # 换角色：刷新预设列表与默认采样参数；用户自由输入/seed 不在 outputs 中，故保留
        return (
            gr.update(
                choices=emotions,
                value=emotions[0] if emotions else None,
            ),
            gr.update(
                choices=actions,
                value=actions[0] if actions else None,
            ),
            gr.update(value=f"{pack.display_name} 正在"),
            pack.description or "",
            status_text(character_id),
            float(pack.model.default_weight),
            int(pack.defaults.steps),
            float(pack.defaults.guidance_scale),
        )

    def on_refresh_status(character_id: str) -> str:
        client.clear_model_cache()
        return status_text(character_id)

    def on_generate(
        character_id: str,
        user_input: str,
        emotion: str | None,
        action: str | None,
        seed: float,
        aspect: str,
        steps: float,
        cfg: float,
        lora_weight: float,
    ):
        # 输入控件不在 outputs 中 → 失败也不会被 Gradio 清空
        req = GenerateRequest(
            character_id=character_id,
            user_input=user_input or "",
            emotion=emotion or None,
            action=action or None,
            seed=int(seed),
            aspect_ratio=aspect,
            steps=int(steps),
            guidance_scale=float(cfg),
            lora_weight=float(lora_weight),
        )
        try:
            result = service.generate(req)
        except Exception as exc:  # noqa: BLE001 — UI 边界，展示可读错误
            LOGGER.exception("generate failed")
            return None, f"生成失败: {exc}", status_text(character_id), ""

        explanation = result.prompt.explanation
        prompt_view = (
            f"positive:\n{result.prompt.positive}\n\n"
            f"negative:\n{result.prompt.negative}"
        )
        if result.ok:
            msg = (
                f"完成（backend={result.backend}, "
                f"{result.width}x{result.height}, seed={result.seed}）\n"
                f"{explanation}"
            )
            return result.image, msg, status_text(character_id), prompt_view

        return (
            None,
            f"生成失败: {result.error}\n{explanation}",
            status_text(character_id),
            prompt_view,
        )

    def on_random_seed() -> int:
        return random.randint(0, 2**31 - 1)

    theme = gr.themes.Soft(
        primary_hue="pink",
        secondary_hue="rose",
        neutral_hue="stone",
    )

    with gr.Blocks(title="DoroFill", theme=theme) as demo:
        gr.Markdown(
            f"# Doro 表情生成器\n"
            f"<small>{DISCLAIMER}</small>"
        )
        status = gr.Textbox(
            label="运行状态",
            value=status_text(default_id),
            interactive=False,
            max_lines=3,
        )
        refresh_btn = gr.Button("重新检测本地环境", size="sm")

        with gr.Row():
            with gr.Column(scale=1):
                character = gr.Dropdown(
                    label="角色",
                    choices=choices,
                    value=default_id,
                    type="value",
                )
                character_hint = gr.Markdown(
                    default_character.description or ""
                )
                input_label = gr.Textbox(
                    label="填空引导",
                    value=f"{default_character.display_name} 正在",
                    interactive=False,
                )
                user_input = gr.Textbox(
                    label="正在____",
                    placeholder="例如：加班赶方案 / holding a coffee cup",
                    lines=2,
                )
                emotion = gr.Radio(
                    label="选择情绪",
                    choices=_preset_choices(default_character.presets.emotions),
                    value=(
                        next(iter(default_character.presets.emotions), None)
                    ),
                )
                action = gr.Radio(
                    label="选择动作",
                    choices=_preset_choices(default_character.presets.actions),
                    value=(
                        next(iter(default_character.presets.actions), None)
                    ),
                )
                generate_btn = gr.Button("生成表情", variant="primary")

                with gr.Accordion("高级设置", open=False):
                    seed = gr.Number(
                        label="Seed",
                        value=42,
                        precision=0,
                    )
                    random_seed_btn = gr.Button("随机 Seed", size="sm")
                    aspect = gr.Dropdown(
                        label="比例",
                        choices=list(ASPECT_RATIOS.keys()),
                        value="1:1",
                    )
                    steps = gr.Slider(
                        label="Steps",
                        minimum=1,
                        maximum=60,
                        step=1,
                        value=default_character.defaults.steps,
                    )
                    cfg = gr.Slider(
                        label="Guidance Scale",
                        minimum=1.0,
                        maximum=15.0,
                        step=0.5,
                        value=default_character.defaults.guidance_scale,
                    )
                    lora_weight = gr.Slider(
                        label="LoRA 强度",
                        minimum=0.0,
                        maximum=1.5,
                        step=0.05,
                        value=default_character.model.default_weight,
                    )

            with gr.Column(scale=1):
                preview = gr.Image(
                    label="生成结果预览",
                    type="pil",
                    height=480,
                )
                message = gr.Textbox(
                    label="说明 / 错误",
                    lines=4,
                    interactive=False,
                )
                prompt_box = gr.Textbox(
                    label="内部 Prompt",
                    lines=8,
                    interactive=False,
                )

        character.change(
            fn=on_character_change,
            inputs=[character],
            outputs=[
                emotion,
                action,
                input_label,
                character_hint,
                status,
                lora_weight,
                steps,
                cfg,
            ],
        )
        refresh_btn.click(
            fn=on_refresh_status,
            inputs=[character],
            outputs=[status],
        )
        random_seed_btn.click(fn=on_random_seed, inputs=None, outputs=[seed])
        generate_btn.click(
            fn=on_generate,
            inputs=[
                character,
                user_input,
                emotion,
                action,
                seed,
                aspect,
                steps,
                cfg,
                lora_weight,
            ],
            outputs=[preview, message, status, prompt_box],
        )

    return demo


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description="DoroFill M2 local txt2img UI")
    parser.add_argument(
        "--characters",
        type=Path,
        default=DEFAULT_CHARACTERS,
        help="角色包根目录",
    )
    parser.add_argument(
        "--comfy-url",
        default=DEFAULT_COMFY_URL,
        help="ComfyUI 地址",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="允许在能力不足时仍可用；若同时 --mock-force 则始终 mock",
    )
    parser.add_argument(
        "--mock-force",
        action="store_true",
        help="强制 mock，不调用 ComfyUI（无 GPU / 验收路径）",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args(argv)

    demo = build_app(
        characters_root=args.characters,
        comfy_url=args.comfy_url,
        mock=bool(args.mock or args.mock_force),
        mock_force=bool(args.mock_force),
    )
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
