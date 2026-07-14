"""Gradio 界面（M2 + M2.5 运行时 / BYOK / 模型检测）。

两栏布局保持不变；新增运行模式、环境检测与会话 Key。
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path
from typing import Any

from dorofill.comfyui.client import ComfyUIClient
from dorofill.credentials import SessionCredentialStore
from dorofill.generation import ASPECT_RATIOS, GenerateRequest, GenerationService
from dorofill.model_manager.catalog import ModelCatalog
from dorofill.model_manager.manager import ModelManager
from dorofill.registry import CharacterRegistry
from dorofill.runtime.detect import detect_gpu, vram_hint_for
from dorofill.runtime.modes import RuntimeMode

LOGGER = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CHARACTERS = REPO_ROOT / "characters"
DEFAULT_COMFY_URL = "http://127.0.0.1:8188"
DEFAULT_CATALOG = REPO_ROOT / "config" / "model_catalog.json"
DEFAULT_DATA_ROOT = REPO_ROOT / "DoroToolData"

DISCLAIMER = "非官方 · 非商业粉丝实验"

MODE_CHOICES = [
    RuntimeMode.AUTO.ui_label(),
    RuntimeMode.LOCAL.ui_label(),
    RuntimeMode.CLOUD.ui_label(),
]

KEY_NOTICE_LOCAL = (
    "**本地版**：API Key 仅保存在当前会话内存，调用云端时留在本机，"
    "不会写入配置文件、数据库或日志。"
)
KEY_NOTICE_PUBLIC = (
    "**公共页**：Gradio 回调运行在服务端，你填写的 API Key **会经过本服务端**，"
    "再转发到云提供商。请仅使用可轮换的密钥，并在结束后点击「清除 Key」。"
    "更稳妥的方案是下载本地版自行运行。"
)


def _character_choices(registry: CharacterRegistry) -> list[tuple[str, str]]:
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
    deployment: str = "local",
    data_root: Path = DEFAULT_DATA_ROOT,
    catalog_path: Path = DEFAULT_CATALOG,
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

    credentials = SessionCredentialStore()
    client = ComfyUIClient(base_url=comfy_url)
    service = GenerationService(
        registry,
        client,
        workflow_root=REPO_ROOT,
        credentials=credentials,
        mock=mock,
        mock_force=mock_force,
    )

    model_manager: ModelManager | None = None
    if catalog_path.is_file():
        try:
            catalog = ModelCatalog.load(catalog_path)
            model_manager = ModelManager(
                data_root,
                catalog,
                get_hf_token=lambda: credentials.get("huggingface"),
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("model catalog unused: %s", type(exc).__name__)

    choices = _character_choices(registry)
    default_id = "doro" if "doro" in registry else registry.ids()[0]
    default_character = registry.get(default_id)
    is_public = deployment.strip().lower() == "public"
    key_notice = KEY_NOTICE_PUBLIC if is_public else KEY_NOTICE_LOCAL

    def status_text(character_id: str, mode_label: str) -> str:
        """状态栏：路由结果 + 缓存 GPU 提示（避免与 route 重复打 Comfy）。"""
        mode = RuntimeMode.from_label(mode_label)
        service.set_mode(mode)
        decision = service.route(character_id, mode=mode)
        gpu = detect_gpu()
        gpu_bit = vram_hint_for(gpu.vram_mb if gpu.available else None)
        if mock_force:
            return f"● 强制 mock | {gpu_bit}"
        if decision.needs_setup:
            steps = " → ".join(decision.setup_steps[:3]) or "见配置向导"
            return (
                f"● 需要配置（{mode.ui_label()}）| {decision.reason} | "
                f"下一步: {steps} | {gpu_bit}"
            )
        assert decision.backend is not None
        return (
            f"● 将使用 {decision.backend.backend_id}（{decision.reason}）| "
            f"{gpu_bit}"
        )

    def on_character_change(character_id: str, mode_label: str):
        pack = registry.get(character_id)
        emotions = _preset_choices(pack.presets.emotions)
        actions = _preset_choices(pack.presets.actions)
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
            status_text(character_id, mode_label),
            float(pack.model.default_weight),
            int(pack.defaults.steps),
            float(pack.defaults.guidance_scale),
        )

    def on_refresh_status(character_id: str, mode_label: str, comfy: str) -> str:
        """显式「检测」：完整环境探测 + 路由。"""
        if comfy.strip():
            service.set_comfy_url(comfy.strip())
        client.clear_model_cache()
        env = service.probe_environment(character_id)
        mode = RuntimeMode.from_label(mode_label)
        decision = service.route(character_id, mode=mode)
        if mock_force:
            return f"● 强制 mock | {env.summary()}"
        if decision.needs_setup:
            steps = " → ".join(decision.setup_steps[:3]) or "见配置向导"
            return (
                f"● 需要配置（{mode.ui_label()}）| {decision.reason} | "
                f"下一步: {steps} | {env.summary()}"
            )
        assert decision.backend is not None
        return (
            f"● 将使用 {decision.backend.backend_id}（{decision.reason}）| "
            f"{env.summary()}"
        )

    def on_mode_change(mode_label: str, character_id: str) -> str:
        return status_text(character_id, mode_label)

    def on_set_key(key: str) -> str:
        credentials.set("huggingface", key)
        if credentials.has("huggingface"):
            return "已保存 Hugging Face Key（仅当前会话内存）"
        return "Key 为空，未保存"

    def on_clear_key() -> tuple[str, str]:
        credentials.clear("huggingface")
        return "", "已清除会话中的 Hugging Face Key"

    def on_catalog_info() -> str:
        if model_manager is None:
            return "未加载模型清单"
        ready = model_manager.list_downloadable()
        all_assets = model_manager.catalog.assets
        lines = [
            f"清单资产 {len(all_assets)} 个；一键下载可用 {len(ready)} 个"
            "（未填完整 sha256/revision/filename 的不进入一键下载）。"
        ]
        for asset in all_assets:
            flag = "可下载" if asset.is_download_ready() else "仅占位/需手动导入"
            lines.append(f"- {asset.id} ({asset.kind}): {flag}")
        return "\n".join(lines)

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
        mode_label: str,
        comfy: str,
    ):
        if comfy.strip():
            service.set_comfy_url(comfy.strip())
        mode = RuntimeMode.from_label(mode_label)
        service.set_mode(mode)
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
            mode=mode,
        )
        try:
            result = service.generate(req)
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("generate failed")
            return None, f"生成失败: {exc}", status_text(character_id, mode_label), ""

        explanation = result.prompt.explanation
        prompt_view = (
            f"positive:\n{result.prompt.positive}\n\n"
            f"negative:\n{result.prompt.negative}"
        )
        if result.ok:
            msg = (
                f"完成（backend={result.backend}, "
                f"{result.width}x{result.height}, seed={result.seed}）\n"
                f"{result.route_reason or ''}\n{explanation}"
            )
            return result.image, msg, status_text(character_id, mode_label), prompt_view

        setup = ""
        if result.setup_steps:
            setup = "\n配置步骤:\n" + "\n".join(
                f"{i}. {s}" for i, s in enumerate(result.setup_steps, 1)
            )
        return (
            None,
            f"生成失败: {result.error}\n{explanation}{setup}",
            status_text(character_id, mode_label),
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
            f"<small>{DISCLAIMER}</small>\n\n"
            f"{key_notice}"
        )

        with gr.Accordion("运行时设置", open=True):
            mode = gr.Radio(
                label="生成方式",
                choices=MODE_CHOICES,
                value=RuntimeMode.AUTO.ui_label(),
            )
            with gr.Row():
                comfy_box = gr.Textbox(
                    label="ComfyUI 地址",
                    value=comfy_url,
                    scale=3,
                )
                detect_btn = gr.Button("检测运行环境", scale=1)
            with gr.Row():
                api_key = gr.Textbox(
                    label="Hugging Face API Key",
                    type="password",
                    placeholder="hf_…（仅会话内存，不写盘）",
                    scale=3,
                )
                save_key_btn = gr.Button("保存 Key", scale=1)
                clear_key_btn = gr.Button("清除 Key", scale=1)
            key_status = gr.Textbox(
                label="Key 状态",
                value="未配置",
                interactive=False,
            )
            catalog_btn = gr.Button("查看可信模型清单", size="sm")
            catalog_info = gr.Textbox(
                label="模型清单",
                interactive=False,
                lines=4,
            )

        status = gr.Textbox(
            label="运行状态",
            value=status_text(default_id, RuntimeMode.AUTO.ui_label()),
            interactive=False,
            max_lines=5,
        )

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
                    seed = gr.Number(label="Seed", value=42, precision=0)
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
            inputs=[character, mode],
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
        mode.change(
            fn=on_mode_change,
            inputs=[mode, character],
            outputs=[status],
        )
        detect_btn.click(
            fn=on_refresh_status,
            inputs=[character, mode, comfy_box],
            outputs=[status],
        )
        save_key_btn.click(fn=on_set_key, inputs=[api_key], outputs=[key_status])
        clear_key_btn.click(
            fn=on_clear_key, inputs=None, outputs=[api_key, key_status]
        )
        catalog_btn.click(fn=on_catalog_info, inputs=None, outputs=[catalog_info])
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
                mode,
                comfy_box,
            ],
            outputs=[preview, message, status, prompt_box],
        )

    return demo


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        description="DoroFill M2.5 runtime / BYOK / model UI"
    )
    parser.add_argument(
        "--characters", type=Path, default=DEFAULT_CHARACTERS, help="角色包根目录"
    )
    parser.add_argument("--comfy-url", default=DEFAULT_COMFY_URL, help="ComfyUI 地址")
    parser.add_argument(
        "--mock",
        action="store_true",
        help="路由失败或后端错误时可回退 mock 占位图",
    )
    parser.add_argument(
        "--mock-force",
        action="store_true",
        help="强制 mock，不调用 ComfyUI / 云 API",
    )
    parser.add_argument(
        "--deployment",
        choices=("local", "public"),
        default="local",
        help="local：Key 留在用户设备声明；public：声明 Key 经服务端",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="模型数据根目录（与程序分离）",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_CATALOG,
        help="可信模型清单 JSON",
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
        deployment=args.deployment,
        data_root=args.data_root,
        catalog_path=args.catalog,
    )
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
