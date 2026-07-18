"""M3：加字样式/换行、无水印、GIF 配置、ZIP 会话隔离。"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from dorofill.export_config import load_export_config
from dorofill.export_io import (
    WATERMARK_ENABLED,
    LocalHistoryStore,
    format_export_name,
    read_gif_meta,
)
from dorofill.fonts import font_supports_cjk, resolve_font_path
from dorofill.text_overlay import TextOverlayRequest, apply_text_overlay, wrap_text
from dorofill.fonts import load_font

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPORT_CONFIG = REPO_ROOT / "config" / "export.json"


def _solid(color: tuple[int, int, int] = (40, 120, 200), size=(320, 240)) -> Image.Image:
    return Image.new("RGB", size, color=color)


def test_export_config_disables_watermark() -> None:
    cfg = load_export_config(EXPORT_CONFIG)
    assert cfg.watermark is False
    assert WATERMARK_ENABLED is False
    assert "white_black_stroke" in cfg.styles
    assert "yellow_black_stroke" in cfg.styles
    assert "black_white_bg" in cfg.styles


def test_wrap_text_splits_long_line() -> None:
    cfg = load_export_config(EXPORT_CONFIG)
    font = load_font(cfg, 24, repo_root=REPO_ROOT)
    long = "加班加班加班加班加班加班加班加班加班加班"
    lines = wrap_text(long, font=font, max_width=80)
    assert len(lines) >= 2
    assert "".join(lines) == long


def test_three_stroke_styles_change_pixels() -> None:
    cfg = load_export_config(EXPORT_CONFIG)
    base = _solid()
    for style_id in (
        "white_black_stroke",
        "yellow_black_stroke",
        "black_white_bg",
    ):
        out = apply_text_overlay(
            base,
            TextOverlayRequest(
                top_text="顶部",
                bottom_text="底部文字测试",
                style_id=style_id,
                font_size=28,
                margin=12,
            ),
            config=cfg,
            repo_root=REPO_ROOT,
        )
        assert out.size == base.size
        assert out.tobytes() != base.tobytes()


def test_empty_overlay_is_noop_copy() -> None:
    cfg = load_export_config(EXPORT_CONFIG)
    base = _solid((10, 20, 30))
    out = apply_text_overlay(
        base, TextOverlayRequest(), config=cfg, repo_root=REPO_ROOT
    )
    assert list(out.get_flattened_data()) == list(base.get_flattened_data())


def test_chinese_font_resolves_on_this_machine_or_skip() -> None:
    cfg = load_export_config(EXPORT_CONFIG)
    path = resolve_font_path(cfg, repo_root=REPO_ROOT)
    if path is None:
        pytest.skip("no CJK font installed / bundled; declare system fallbacks in config")
    assert font_supports_cjk(cfg, repo_root=REPO_ROOT)
    img = apply_text_overlay(
        _solid(),
        TextOverlayRequest(top_text="中文加字正常", style_id="white_black_stroke"),
        config=cfg,
        repo_root=REPO_ROOT,
    )
    # 粗检：画布不全黑/全白，且与纯色底有差异（避免 tofu 时可能仍改像素，主要确认不抛错）
    assert img.size == (320, 240)
    assert img.tobytes() != _solid().tobytes()


def test_png_gif_zip_stable_names_and_session_isolation(tmp_path: Path) -> None:
    cfg = load_export_config(EXPORT_CONFIG)
    store_a = LocalHistoryStore(tmp_path / "history", session_id="session_a", config=cfg)
    store_b = LocalHistoryStore(tmp_path / "history", session_id="session_b", config=cfg)

    img = _solid()
    # 在 B 会话投放干扰文件，A 的 ZIP 不得打入
    noise = store_b.session_dir / "other_user_secret.png"
    Image.new("RGB", (8, 8), (255, 0, 0)).save(noise)

    stamp = "20260714T120000Z"
    overlay = TextOverlayRequest(top_text="无水印", style_id="yellow_black_stroke")
    png = store_a.export_png(
        img,
        character_id="doro",
        seed=42,
        stamp=stamp,
        overlay=overlay,
        repo_root=REPO_ROOT,
    )
    gif = store_a.export_gif(
        img,
        character_id="doro",
        seed=42,
        stamp=stamp,
        overlay=overlay,
        repo_root=REPO_ROOT,
    )
    zpath = store_a.export_zip(
        character_id="doro",
        seed=42,
        stamp=stamp,
        members=[png, gif],
    )

    assert png.name == format_export_name(
        cfg.png_name_pattern, character_id="doro", stamp=stamp, seed=42
    )
    assert gif.name == format_export_name(
        cfg.gif_name_pattern, character_id="doro", stamp=stamp, seed=42
    )
    assert zpath.name == format_export_name(
        cfg.zip_name_pattern, character_id="doro", stamp=stamp, seed=42
    )
    assert png.parent == store_a.session_dir
    assert gif.parent == store_a.session_dir

    meta = read_gif_meta(gif)
    assert meta["frames"] == cfg.gif_frame_count
    assert meta["loop"] == cfg.gif_loop
    assert all(d == cfg.gif_frame_duration_ms for d in meta["durations_ms"])

    with zipfile.ZipFile(zpath) as zf:
        names = set(zf.namelist())
    assert png.name in names
    assert gif.name in names
    assert "other_user_secret.png" not in names
    assert names == {png.name, gif.name}

    with pytest.raises(ValueError, match="outside session"):
        store_a.export_zip(
            character_id="doro",
            seed=1,
            stamp="20260714T120001Z",
            members=[noise],
        )


def test_no_watermark_drawn_in_corner() -> None:
    """导出前后角落不应被植入固定水印色块。"""
    cfg = load_export_config(EXPORT_CONFIG)
    base = _solid((90, 90, 90))
    # 角落标记便于对比
    draw = ImageDraw.Draw(base)
    draw.rectangle((0, 0, 4, 4), fill=(1, 2, 3))
    out = apply_text_overlay(
        base,
        TextOverlayRequest(bottom_text="表情"),
        config=cfg,
        repo_root=REPO_ROOT,
    )
    assert out.getpixel((0, 0)) == (1, 2, 3)
    assert out.getpixel((2, 2)) == (1, 2, 3)


def test_app_module_has_no_watermark_toggle() -> None:
    text = (REPO_ROOT / "src" / "dorofill" / "app.py").read_text(encoding="utf-8")
    # 文案会提到「无水印开关」/内部禁用检查，但不能出现可交互水印控件。
    # 允许其它 Checkbox（如「启动时预加载模型」）与 watermark 禁用守卫并存。
    assert "watermark_toggle" not in text.lower()
    assert 'label="水印"' not in text
    assert "label='水印'" not in text
    assert "输出始终无水印" in text
    lower = text.lower()
    assert "gr.checkbox" not in lower or "watermark" not in _checkbox_label_blob(text)


def _checkbox_label_blob(text: str) -> str:
    """Collect nearby text around Checkbox constructors for watermark-label checks."""
    import re

    chunks: list[str] = []
    for match in re.finditer(r"gr\.Checkbox\s*\((.*?)\)", text, flags=re.I | re.S):
        chunks.append(match.group(1).lower())
    return "\n".join(chunks)
