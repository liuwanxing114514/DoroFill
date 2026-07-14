"""导出 / 加字规格配置（全部进 JSON，禁止散落硬编码）。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPORT_CONFIG = REPO_ROOT / "config" / "export.json"


@dataclass(frozen=True, slots=True)
class TextStyleSpec:
    id: str
    label: str
    fill: tuple[int, int, int]
    stroke_fill: tuple[int, int, int] | None
    stroke_width: int
    background: tuple[int, int, int] | None
    background_padding: int = 8


@dataclass(frozen=True, slots=True)
class ExportConfig:
    """无水印导出与加字的统一配置视图。"""

    schema_version: int
    watermark: bool
    png_max_side: int | None
    png_optimize: bool
    gif_frame_count: int
    gif_frame_duration_ms: int
    gif_loop: int
    gif_max_side: int | None
    gif_colors: int
    default_font_size: int
    default_margin: int
    default_stroke_width: int
    default_style_id: str
    styles: dict[str, TextStyleSpec]
    history_root_subdir: str
    zip_name_pattern: str
    png_name_pattern: str
    gif_name_pattern: str
    bundled_font_dir: str
    preferred_font_filenames: tuple[str, ...]
    system_font_fallbacks: tuple[str, ...]
    source_path: Path | None = None

    def style_labels(self) -> list[tuple[str, str]]:
        """UI：(显示名, style_id)。"""
        return [(s.label, s.id) for s in self.styles.values()]

    def require_style(self, style_id: str) -> TextStyleSpec:
        if style_id not in self.styles:
            known = ", ".join(self.styles)
            raise KeyError(f"unknown text style {style_id!r}; known: {known}")
        return self.styles[style_id]


def _rgb(value: Any) -> tuple[int, int, int] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"expected RGB list of 3 ints, got {value!r}")
    return int(value[0]), int(value[1]), int(value[2])


def load_export_config(path: Path | None = None) -> ExportConfig:
    config_path = Path(path) if path is not None else DEFAULT_EXPORT_CONFIG
    data = json.loads(config_path.read_text(encoding="utf-8"))
    return parse_export_config(data, source_path=config_path)


def parse_export_config(
    data: dict[str, Any], *, source_path: Path | None = None
) -> ExportConfig:
    text = data.get("text") or {}
    png = data.get("png") or {}
    gif = data.get("gif") or {}
    history = data.get("history") or {}
    fonts = data.get("fonts") or {}
    styles_raw = text.get("styles") or {}
    styles: dict[str, TextStyleSpec] = {}
    for style_id, raw in styles_raw.items():
        stroke = raw.get("stroke_width")
        styles[style_id] = TextStyleSpec(
            id=style_id,
            label=str(raw.get("label") or style_id),
            fill=_rgb(raw.get("fill")) or (255, 255, 255),
            stroke_fill=_rgb(raw.get("stroke_fill")),
            stroke_width=int(stroke if stroke is not None else 0),
            background=_rgb(raw.get("background")),
            background_padding=int(raw.get("background_padding") or 8),
        )
    if not styles:
        raise ValueError("export config must declare at least one text style")

    default_style = str(
        text.get("default_style_id") or next(iter(styles))
    )
    if default_style not in styles:
        raise ValueError(f"default_style_id {default_style!r} missing in styles")

    max_side = png.get("max_side")
    gif_max = gif.get("max_side")
    return ExportConfig(
        schema_version=int(data.get("schema_version") or 1),
        watermark=bool(data.get("watermark", False)),
        png_max_side=int(max_side) if max_side is not None else None,
        png_optimize=bool(png.get("optimize", True)),
        gif_frame_count=max(1, int(gif.get("frame_count") or 8)),
        gif_frame_duration_ms=max(20, int(gif.get("frame_duration_ms") or 120)),
        gif_loop=int(gif.get("loop") if gif.get("loop") is not None else 0),
        gif_max_side=int(gif_max) if gif_max is not None else None,
        gif_colors=max(2, int(gif.get("colors") or 256)),
        default_font_size=max(8, int(text.get("default_font_size") or 48)),
        default_margin=max(0, int(text.get("default_margin") or 24)),
        default_stroke_width=max(0, int(text.get("default_stroke_width") or 4)),
        default_style_id=default_style,
        styles=styles,
        history_root_subdir=str(history.get("root_subdir") or "history"),
        zip_name_pattern=str(
            history.get("zip_name_pattern")
            or "dorofill_{character_id}_{stamp}_{seed}.zip"
        ),
        png_name_pattern=str(
            history.get("png_name_pattern")
            or "dorofill_{character_id}_{stamp}_{seed}.png"
        ),
        gif_name_pattern=str(
            history.get("gif_name_pattern")
            or "dorofill_{character_id}_{stamp}_{seed}.gif"
        ),
        bundled_font_dir=str(fonts.get("bundled_dir") or "assets/fonts"),
        preferred_font_filenames=tuple(
            str(x) for x in (fonts.get("preferred_filenames") or ())
        ),
        system_font_fallbacks=tuple(
            str(x) for x in (fonts.get("system_fallbacks") or ())
        ),
        source_path=source_path,
    )
