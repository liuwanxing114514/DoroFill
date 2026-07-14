"""加字纯函数：顶/底文字、描边样式、字号/边距/自动换行。无水印。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageFont

from dorofill.export_config import ExportConfig, TextStyleSpec, load_export_config
from dorofill.fonts import load_font

TextPosition = Literal["top", "bottom"]


@dataclass(frozen=True, slots=True)
class TextOverlayRequest:
    top_text: str = ""
    bottom_text: str = ""
    style_id: str | None = None
    font_size: int | None = None
    margin: int | None = None
    stroke_width: int | None = None


def _text_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> int:
    if not text:
        return 0
    # FreeTypeFont.getlength 比反复 textbbox 便宜，适合逐字量宽换行。
    getlength = getattr(font, "getlength", None)
    if callable(getlength):
        try:
            return max(0, int(getlength(text)))
        except Exception:  # noqa: BLE001 — 个别字体实现不稳定时回退
            pass
    bbox = draw.textbbox((0, 0), text, font=font)
    return max(0, int(bbox[2] - bbox[0]))


def _line_height(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
) -> int:
    bbox = draw.textbbox((0, 0), "靐Mg", font=font)
    return max(1, int(bbox[3] - bbox[1]))


def wrap_text(
    text: str,
    *,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    max_width: int,
    draw: ImageDraw.ImageDraw | None = None,
) -> list[str]:
    """按像素宽度自动换行；保留显式换行。中文按字断开。"""
    raw = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not raw.strip():
        return []
    drawer = draw or ImageDraw.Draw(Image.new("RGB", (8, 8)))
    lines: list[str] = []
    for paragraph in raw.split("\n"):
        if not paragraph:
            lines.append("")
            continue
        current = ""
        for ch in paragraph:
            trial = current + ch
            if _text_width(drawer, trial, font) <= max_width or not current:
                current = trial
            else:
                lines.append(current)
                current = ch
        lines.append(current)
    return lines


def apply_text_overlay(
    image: Image.Image,
    request: TextOverlayRequest,
    *,
    config: ExportConfig | None = None,
    repo_root: Path | None = None,
) -> Image.Image:
    """在图像副本上叠加顶/底文字。永不加水印。"""
    cfg = config or load_export_config()
    if cfg.watermark:
        raise RuntimeError("watermark must remain disabled for DoroFill MVP")

    top = (request.top_text or "").strip()
    bottom = (request.bottom_text or "").strip()
    if not top and not bottom:
        return image.convert("RGB") if image.mode != "RGB" else image.copy()

    style = cfg.require_style(request.style_id or cfg.default_style_id)
    font_size = int(request.font_size or cfg.default_font_size)
    margin = int(
        request.margin if request.margin is not None else cfg.default_margin
    )
    if request.stroke_width is not None:
        stroke_width = int(request.stroke_width)
    elif style.stroke_width:
        stroke_width = int(style.stroke_width)
    else:
        stroke_width = int(cfg.default_stroke_width)
    # 白底样式不再叠加描边，避免描边渗出底色。
    if style.background is not None:
        stroke_width = 0

    base = image.convert("RGB").copy()
    draw = ImageDraw.Draw(base)
    font = load_font(cfg, font_size, repo_root=repo_root)
    max_width = max(8, base.width - 2 * margin)
    line_h = _line_height(draw, font)
    gap = max(4, line_h // 6)

    if top:
        _draw_block(
            draw,
            wrap_text(top, font=font, max_width=max_width, draw=draw),
            position="top",
            style=style,
            font=font,
            margin=margin,
            stroke_width=stroke_width,
            line_height=line_h,
            gap=gap,
            image_size=base.size,
        )
    if bottom:
        _draw_block(
            draw,
            wrap_text(bottom, font=font, max_width=max_width, draw=draw),
            position="bottom",
            style=style,
            font=font,
            margin=margin,
            stroke_width=stroke_width,
            line_height=line_h,
            gap=gap,
            image_size=base.size,
        )
    return base


def _draw_block(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    *,
    position: TextPosition,
    style: TextStyleSpec,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    margin: int,
    stroke_width: int,
    line_height: int,
    gap: int,
    image_size: tuple[int, int],
) -> None:
    if not lines:
        return
    width, height = image_size
    block_h = len(lines) * line_height + max(0, len(lines) - 1) * gap
    pad = style.background_padding if style.background is not None else 0

    if position == "top":
        y0 = margin + pad
    else:
        y0 = height - margin - pad - block_h

    if style.background is not None:
        max_line_w = max((_text_width(draw, line, font) for line in lines), default=0)
        bg_left = max(0, (width - max_line_w) // 2 - pad)
        bg_right = min(width, (width + max_line_w) // 2 + pad)
        bg_top = max(0, y0 - pad)
        bg_bottom = min(height, y0 + block_h + pad)
        draw.rectangle(
            (bg_left, bg_top, bg_right, bg_bottom),
            fill=style.background,
        )

    y = y0
    for line in lines:
        tw = _text_width(draw, line, font)
        x = max(margin, (width - tw) // 2)
        if stroke_width > 0 and style.stroke_fill is not None:
            draw.text(
                (x, y),
                line,
                fill=style.fill,
                font=font,
                stroke_width=stroke_width,
                stroke_fill=style.stroke_fill,
            )
        else:
            draw.text((x, y), line, fill=style.fill, font=font)
        y += line_height + gap
