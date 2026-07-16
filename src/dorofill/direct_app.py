"""Single-command local UI and one-shot smoke entry for the frozen M4 LoRA."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from dorofill.direct_inference import (
    DEFAULT_NEGATIVE_PROMPT,
    DirectInferencePaths,
    DirectInferenceRequest,
    SdScriptsDirectBackend,
)
from dorofill.registry import CharacterRegistry

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PYTHON = Path(r"D:\app\envs\llm-rocm\Scripts\python.exe")
DEFAULT_SD_SCRIPTS = Path(r"D:\app\sd-scripts\sd-scripts-main")
DEFAULT_BASE_MODEL = Path(
    r"D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors"
    r"\animagine-xl-4.0.safetensors"
)
DEFAULT_LORA = REPO_ROOT / (
    r"data\doro\train\m4_v1_training_runs\v1_20260716_r1_frozen_retry2"
    r"\animagine_xl4_rank16_1500\doro_m4_v1_rank16_step1500.safetensors"
)
DEFAULT_OUTPUT = REPO_ROOT / "outputs" / "direct_inference"


def build_backend(args: argparse.Namespace) -> SdScriptsDirectBackend:
    registry = CharacterRegistry()
    discovered = registry.load(REPO_ROOT / "characters")
    if discovered.errors:
        logging.warning("character discovery warnings: %s", discovered.errors)
    character = registry.get(args.character)
    return SdScriptsDirectBackend(
        DirectInferencePaths(
            python=Path(args.python),
            sd_scripts_dir=Path(args.sd_scripts),
            base_model=Path(args.base_model),
            lora=Path(args.lora),
            output_root=Path(args.output_dir),
        ),
        trigger=character.model.trigger_token,
        base_prompt=character.prompt.base_prompt,
    )


def make_request(args: argparse.Namespace) -> DirectInferenceRequest:
    return DirectInferenceRequest(
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        seed=args.seed,
        width=args.width,
        height=args.height,
        steps=args.steps,
        cfg=args.cfg,
        lora_weight=args.lora_weight,
        sampler=args.sampler,
    )


def build_ui(backend: SdScriptsDirectBackend):
    import gradio as gr

    def generate(prompt, negative, seed, width, height, steps, cfg, weight, sampler):
        try:
            result = backend.generate(
                DirectInferenceRequest(
                    prompt=str(prompt or ""),
                    negative_prompt=str(negative or ""),
                    seed=int(seed),
                    width=int(width),
                    height=int(height),
                    steps=int(steps),
                    cfg=float(cfg),
                    lora_weight=float(weight),
                    sampler=str(sampler),
                )
            )
            status = (
                f"生成完成：{result.image_path}\n\n"
                f"参数：{result.parameters_path}\n\n日志：{result.log_path}\n\n"
                f"实际 Prompt：{result.positive_prompt}"
            )
            return str(result.image_path), status
        except Exception as exc:  # noqa: BLE001 - UI must preserve all inputs
            logging.exception("direct inference failed")
            return None, f"生成失败：{exc}"

    with gr.Blocks(title="Doro 本地 LoRA 推理") as app:
        gr.Markdown(
            "# Doro 本地 LoRA 推理\n"
            "使用现有 Animagine XL 4.0 + M4 冻结 1500-step LoRA；"
            "自动注入唯一触发词 `drx_doro`。一次只生成一张，输出无水印。"
        )
        with gr.Row():
            with gr.Column():
                prompt = gr.Textbox(
                    label="Prompt",
                    value="happy expression, waving, full body, simple white background, 2d anime illustration",
                    lines=4,
                )
                negative = gr.Textbox(label="Negative Prompt", value=DEFAULT_NEGATIVE_PROMPT, lines=3)
                with gr.Row():
                    seed = gr.Number(label="Seed", value=2026071501, precision=0)
                    sampler = gr.Dropdown(label="Sampler", choices=["Euler a", "Euler"], value="Euler a")
                with gr.Row():
                    width = gr.Slider(512, 1536, value=1024, step=64, label="宽度")
                    height = gr.Slider(512, 1536, value=1024, step=64, label="高度")
                with gr.Row():
                    steps = gr.Slider(1, 100, value=28, step=1, label="Steps")
                    cfg = gr.Slider(1, 20, value=6.5, step=0.1, label="CFG")
                    weight = gr.Slider(0, 2, value=0.85, step=0.05, label="LoRA weight")
                button = gr.Button("生成", variant="primary")
            with gr.Column():
                image = gr.Image(label="生成结果", type="filepath")
                status = gr.Markdown()
        button.click(
            generate,
            inputs=[prompt, negative, seed, width, height, steps, cfg, weight, sampler],
            outputs=[image, status],
        )
    return app


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Doro frozen-M4 direct local inference")
    p.add_argument("--one-shot", action="store_true", help="生成一张后退出，不启动 UI")
    p.add_argument("--prompt", default="happy expression, waving, full body, simple white background, 2d anime illustration")
    p.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE_PROMPT)
    p.add_argument("--seed", type=int, default=2026071501)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--steps", type=int, default=28)
    p.add_argument("--cfg", type=float, default=6.5)
    p.add_argument("--lora-weight", type=float, default=0.85)
    p.add_argument("--sampler", choices=["Euler a", "Euler"], default="Euler a")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7861)
    p.add_argument("--python", default=str(DEFAULT_PYTHON))
    p.add_argument("--sd-scripts", default=str(DEFAULT_SD_SCRIPTS))
    p.add_argument("--base-model", default=str(DEFAULT_BASE_MODEL))
    p.add_argument("--lora", default=str(DEFAULT_LORA))
    p.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    p.add_argument("--character", default="doro", help="读取角色包中的 trigger/base prompt")
    return p


def main() -> None:
    args = parser().parse_args()
    backend = build_backend(args)
    backend.preflight()
    if args.one_shot:
        result = backend.generate(make_request(args))
        print(f"IMAGE={result.image_path}")
        print(f"PARAMETERS={result.parameters_path}")
        print(f"LOG={result.log_path}")
        return
    app = build_ui(backend)
    app.queue(default_concurrency_limit=1).launch(
        server_name=args.host,
        server_port=args.port,
        inbrowser=False,
        show_error=True,
    )


if __name__ == "__main__":
    main()
