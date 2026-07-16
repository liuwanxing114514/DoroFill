"""Gradio 界面（M2–M3：运行时 / BYOK / 加字与导出）。

两栏生成流程保持不变；加字与导出为独立 CPU 模块，不经生成锁。
界面无水印开关；输出始终无水印。
"""

from __future__ import annotations

import argparse
import logging
import random
from pathlib import Path
from typing import Any

from PIL import Image

from dorofill.comfyui.client import ComfyUIClient
from dorofill.credentials import SessionCredentialStore
from dorofill.export_config import load_export_config
from dorofill.export_io import LocalHistoryStore, WATERMARK_ENABLED
from dorofill.fonts import resolve_font_path
from dorofill.generation import ASPECT_RATIOS, GenerateRequest, GenerationService
from dorofill.model_manager.catalog import ModelCatalog
from dorofill.model_manager.manager import ModelManager
from dorofill.registry import CharacterRegistry
from dorofill.runtime.detect import detect_gpu, vram_hint_for
from dorofill.runtime.modes import RuntimeMode
from dorofill.text_overlay import TextOverlayRequest

LOGGER = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_RESOURCE_ROOT = Path(__file__).resolve().parent / "_resources"
RESOURCE_ROOT = REPO_ROOT if (REPO_ROOT / "characters").is_dir() else PACKAGE_RESOURCE_ROOT
DEFAULT_CHARACTERS = RESOURCE_ROOT / "characters"
DEFAULT_COMFY_URL = "http://127.0.0.1:8188"
DEFAULT_CATALOG = RESOURCE_ROOT / "config" / "model_catalog.json"
DEFAULT_EXPORT_CONFIG = RESOURCE_ROOT / "config" / "export.json"
DEFAULT_DATA_ROOT = REPO_ROOT / "DoroToolData"
DEFAULT_HISTORY_ROOT = REPO_ROOT / "outputs" / "history"

DISCLAIMER = "非官方 · 非商业粉丝实验"
DEMO_ONLY_NOTICE = (
    "**CPU 配置/演示模式**：不会运行或模拟 SDXL，生成按钮已禁用。"
    "你仍可检测配置、查看模型清单、上传本地样图、加字并导出 PNG/GIF/ZIP。"
)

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
    demo_only: bool = False,
    deployment: str = "local",
    data_root: Path = DEFAULT_DATA_ROOT,
    catalog_path: Path = DEFAULT_CATALOG,
    export_config_path: Path = DEFAULT_EXPORT_CONFIG,
    history_root: Path = DEFAULT_HISTORY_ROOT,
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
        workflow_root=RESOURCE_ROOT,
        credentials=credentials,
        mock=mock,
        mock_force=bool(mock_force or demo_only),
    )

    export_cfg = load_export_config(export_config_path)
    if export_cfg.watermark or WATERMARK_ENABLED:
        raise RuntimeError("watermark must stay disabled")
    history = LocalHistoryStore(Path(history_root), config=export_cfg)
    style_choices = export_cfg.style_labels()
    style_id_by_label = {label: sid for label, sid in style_choices}
    style_ids = {sid for _, sid in style_choices}
    default_style = export_cfg.default_style_id
    font_path = resolve_font_path(export_cfg, repo_root=REPO_ROOT)
    has_cjk_font = font_path is not None
    font_note = (
        f"中文字体: {font_path}"
        if has_cjk_font
        else (
            "未找到中文字体：请将 NotoSansSC 等放入 assets/fonts/，"
            "或安装系统字体（Windows 微软雅黑等）。缺字时可能出现方框。"
        )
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
        if demo_only:
            return "● CPU 配置/演示模式（不运行 SDXL）"
        gpu = detect_gpu()
        gpu_bit = vram_hint_for(gpu.vram_mb if gpu.available else None)
        decision = service.route(character_id, mode=mode)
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
        if demo_only:
            return f"● CPU 配置/演示模式（不运行 SDXL） | {env.summary()}"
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
            return (
                None,
                f"生成失败: {exc}",
                status_text(character_id, mode_label),
                "",
                None,
            )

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
            return (
                result.image,
                msg,
                status_text(character_id, mode_label),
                prompt_view,
                result.image,
            )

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
            None,
        )

    def on_random_seed() -> int:
        return random.randint(0, 2**31 - 1)

    def _overlay_request(
        top_text: str,
        bottom_text: str,
        style_label_or_id: str,
        font_size: float,
        margin: float,
    ) -> TextOverlayRequest:
        if style_label_or_id in style_id_by_label:
            style_id = style_id_by_label[style_label_or_id]
        elif style_label_or_id in style_ids:
            style_id = style_label_or_id
        else:
            style_id = default_style
        return TextOverlayRequest(
            top_text=top_text or "",
            bottom_text=bottom_text or "",
            style_id=style_id,
            font_size=int(font_size),
            margin=int(margin),
        )

    def _resolve_source(
        last_image: Image.Image | None,
        sample_image: Image.Image | None,
    ) -> Image.Image | None:
        # 样图优先：便于无 GPU / mock 时只验证加字导出。
        if sample_image is not None:
            return sample_image
        return last_image

    def on_preview_overlay(
        last_image: Image.Image | None,
        sample_image: Image.Image | None,
        top_text: str,
        bottom_text: str,
        style_value: str,
        font_size: float,
        margin: float,
    ):
        source = _resolve_source(last_image, sample_image)
        if source is None:
            return None, "请先生成，或上传本地样图后再预览加字"
        try:
            req = _overlay_request(
                top_text, bottom_text, style_value, font_size, margin
            )
            out = history.prepare_image(source, req, repo_root=REPO_ROOT)
            note = "加字预览已更新（无水印）"
            if not has_cjk_font:
                note += "；警告：当前未解析到 CJK 字体"
            return out, note
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("overlay preview failed")
            # 失败时保留用户输入与上次预览来源，不清空控件。
            return last_image, f"加字预览失败: {exc}"

    def on_export(
        kind: str,
        last_image: Image.Image | None,
        sample_image: Image.Image | None,
        character_id: str,
        seed: float,
        top_text: str,
        bottom_text: str,
        style_value: str,
        font_size: float,
        margin: float,
    ):
        """CPU 导出：不调用 GenerationService，不占用生成锁。"""
        source = _resolve_source(last_image, sample_image)
        if source is None:
            return None, None, None, "无可用图片：请先生成或上传样图"
        try:
            req = _overlay_request(
                top_text, bottom_text, style_value, font_size, margin
            )
            seed_i = int(seed)
            if kind == "png":
                path = history.export_png(
                    source,
                    character_id=character_id,
                    seed=seed_i,
                    overlay=req,
                    repo_root=REPO_ROOT,
                )
                return str(path), None, None, f"已导出 PNG（无水印）: {path}"
            if kind == "gif":
                path = history.export_gif(
                    source,
                    character_id=character_id,
                    seed=seed_i,
                    overlay=req,
                    repo_root=REPO_ROOT,
                )
                return (
                    None,
                    str(path),
                    None,
                    (
                        f"已导出循环 GIF（frames={export_cfg.gif_frame_count}, "
                        f"duration={export_cfg.gif_frame_duration_ms}ms, "
                        f"loop={export_cfg.gif_loop}）: {path}"
                    ),
                )
            # zip: 先写 png+gif 再打包本会话产物
            artifacts = history.export_bundle(
                source,
                character_id=character_id,
                seed=seed_i,
                overlay=req,
                repo_root=REPO_ROOT,
                include_png=True,
                include_gif=True,
                include_zip=True,
            )
            return (
                str(artifacts.png_path) if artifacts.png_path else None,
                str(artifacts.gif_path) if artifacts.gif_path else None,
                str(artifacts.zip_path) if artifacts.zip_path else None,
                (
                    f"已导出 ZIP（仅本机会话 {history.session_id}）: "
                    f"{artifacts.zip_path}"
                ),
            )
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("export failed")
            return None, None, None, f"导出失败: {exc}"

    theme = gr.themes.Soft(
        primary_hue="pink",
        secondary_hue="rose",
        neutral_hue="stone",
    )

    with gr.Blocks(title="DoroFill", theme=theme) as demo:
        gr.Markdown(
            f"# Doro 表情生成器\n"
            f"<small>{DISCLAIMER}</small>\n\n"
            f"{key_notice}\n\n"
            f"输出始终无水印。{font_note}"
        )
        if demo_only:
            gr.Markdown(DEMO_ONLY_NOTICE)
        last_image_state = gr.State(None)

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
                generate_btn = gr.Button(
                    "生成表情（演示模式已禁用）" if demo_only else "生成表情",
                    variant="primary",
                    interactive=not demo_only,
                )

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

        with gr.Accordion("加字与导出（CPU，无水印）", open=True):
            gr.Markdown(
                "生成排队 concurrency=1；加字/压缩为独立 CPU 路径，"
                "可在无 GPU / mock / 本地样图上验证。"
                f"本机历史会话: `{history.session_id}`"
            )
            sample_image = gr.Image(
                label="本地样图（可选，无生成结果时用其验证加字/导出）",
                type="pil",
                height=200,
            )
            with gr.Row():
                top_text = gr.Textbox(label="顶部文字", lines=2)
                bottom_text = gr.Textbox(label="底部文字", lines=2)
            text_style = gr.Radio(
                label="描边样式",
                choices=style_choices,
                value=default_style,
            )
            with gr.Row():
                font_size = gr.Slider(
                    label="字号",
                    minimum=12,
                    maximum=128,
                    step=1,
                    value=export_cfg.default_font_size,
                )
                text_margin = gr.Slider(
                    label="边距",
                    minimum=0,
                    maximum=120,
                    step=1,
                    value=export_cfg.default_margin,
                )
            overlay_btn = gr.Button("预览加字")
            overlay_preview = gr.Image(
                label="加字预览",
                type="pil",
                height=360,
            )
            export_msg = gr.Textbox(
                label="导出说明 / 错误",
                lines=2,
                interactive=False,
            )
            with gr.Row():
                png_btn = gr.Button("导出 PNG")
                gif_btn = gr.Button("导出 GIF")
                zip_btn = gr.Button("导出历史 ZIP")
            with gr.Row():
                png_file = gr.File(label="PNG 文件")
                gif_file = gr.File(label="GIF 文件")
                zip_file = gr.File(label="ZIP 文件")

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
            outputs=[
                preview,
                message,
                status,
                prompt_box,
                last_image_state,
            ],
        )
        overlay_btn.click(
            fn=on_preview_overlay,
            inputs=[
                last_image_state,
                sample_image,
                top_text,
                bottom_text,
                text_style,
                font_size,
                text_margin,
            ],
            outputs=[overlay_preview, export_msg],
        )
        png_btn.click(
            fn=lambda *args: on_export("png", *args),
            inputs=[
                last_image_state,
                sample_image,
                character,
                seed,
                top_text,
                bottom_text,
                text_style,
                font_size,
                text_margin,
            ],
            outputs=[png_file, gif_file, zip_file, export_msg],
        )
        gif_btn.click(
            fn=lambda *args: on_export("gif", *args),
            inputs=[
                last_image_state,
                sample_image,
                character,
                seed,
                top_text,
                bottom_text,
                text_style,
                font_size,
                text_margin,
            ],
            outputs=[png_file, gif_file, zip_file, export_msg],
        )
        zip_btn.click(
            fn=lambda *args: on_export("zip", *args),
            inputs=[
                last_image_state,
                sample_image,
                character,
                seed,
                top_text,
                bottom_text,
                text_style,
                font_size,
                text_margin,
            ],
            outputs=[png_file, gif_file, zip_file, export_msg],
        )

    return demo


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        description="DoroFill Gradio UI（生成 + 加字导出）"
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
        "--demo-only",
        action="store_true",
        help="CPU 配置/演示入口：禁用生成，不运行或模拟 SDXL；保留加字导出",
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
    parser.add_argument(
        "--export-config",
        type=Path,
        default=DEFAULT_EXPORT_CONFIG,
        help="加字/导出规格 JSON",
    )
    parser.add_argument(
        "--history-root",
        type=Path,
        default=DEFAULT_HISTORY_ROOT,
        help="本机导出历史根目录（按会话子目录隔离）",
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
        demo_only=bool(args.demo_only),
        deployment=args.deployment,
        data_root=args.data_root,
        catalog_path=args.catalog,
        export_config_path=args.export_config,
        history_root=args.history_root,
    )
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
