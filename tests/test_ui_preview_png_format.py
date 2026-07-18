"""生成预览下载与应用保存统一为 PNG（非 Gradio 默认 WebP）。"""

from __future__ import annotations

import tempfile
from pathlib import Path

from PIL import Image

from dorofill.app import build_app, pack_generate_ui_outputs
from dorofill.export_io import LocalHistoryStore

REPO = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _build(tmp_path: Path):
    data = tmp_path / "data"
    data.mkdir()
    return build_app(
        characters_root=REPO / "characters",
        data_root=data,
        history_root=tmp_path / "history",
        resource_root=REPO,
        mock_force=True,
        demo_only=True,
    )


def _preview_component(demo) -> dict:
    cfg = demo.get_config_file()
    for comp in cfg["components"]:
        props = comp.get("props") or {}
        if props.get("label") == "预览" and comp.get("type") == "image":
            return comp
    raise AssertionError("preview Image component not found")


def test_preview_image_configured_as_png(tmp_path: Path) -> None:
    demo = _build(tmp_path)
    props = _preview_component(demo).get("props") or {}
    assert props.get("format") == "png"
    assert "download" in (props.get("buttons") or [])


def test_gradio_postprocess_download_is_real_png() -> None:
    """模拟 generate 返回 PIL 后，Gradio 以组件 format=png 写出的下载文件。"""
    from gradio import image_utils

    src = Image.new("RGB", (32, 48), color=(11, 22, 33))
    with tempfile.TemporaryDirectory() as cache:
        data = image_utils.postprocess_image(
            src, cache_dir=cache, format="png"
        )
        path = Path(data.path)
        assert path.suffix.lower() == ".png"
        assert (data.orig_name or path.name).lower().endswith(".png")
        raw = path.read_bytes()
        assert raw[:8] == PNG_MAGIC
        # 无损：像素与尺寸与源图一致
        roundtrip = Image.open(path)
        assert roundtrip.size == src.size
        assert roundtrip.convert("RGB").getpixel((0, 0)) == (11, 22, 33)


def test_gradio_default_webp_is_what_we_avoided() -> None:
    from gradio import image_utils

    src = Image.new("RGB", (8, 8), color=(1, 2, 3))
    with tempfile.TemporaryDirectory() as cache:
        data = image_utils.postprocess_image(
            src, cache_dir=cache, format="webp"
        )
        path = Path(data.path)
        assert path.suffix.lower() == ".webp"
        assert path.read_bytes()[:4] == b"RIFF"


def test_app_save_export_png_magic_and_same_size(tmp_path: Path) -> None:
    src = Image.new("RGB", (40, 24), color=(200, 100, 50))
    store = LocalHistoryStore(tmp_path / "hist")
    path = store.export_png(
        src,
        character_id="doro",
        seed=42,
        overlay=None,
        repo_root=REPO,
    )
    assert path.suffix.lower() == ".png"
    assert path.read_bytes()[:8] == PNG_MAGIC
    saved = Image.open(path)
    # export_png 可能按配置 resize；此处默认应保持原尺寸（png_max_side 通常更大）
    assert saved.size == src.size


def test_generate_callback_returns_pil_shared_with_save() -> None:
    """generate 回写的是同一份 PIL，供预览下载编码与保存共用，非 WebP 路径。"""
    src = Image.new("RGB", (16, 16), color=(9, 8, 7))
    image, _msg, state, _hist = pack_generate_ui_outputs(
        image=src,
        message="完成",
        last_image=None,
        history_images=[],
    )
    assert isinstance(image, Image.Image)
    assert image is src
    assert state is src


def test_download_and_save_same_pixels_no_webp_roundtrip(tmp_path: Path) -> None:
    """下载（Gradio PNG 编码）与保存（export_png）同源 PIL，尺寸一致、非 WebP 转存。"""
    from gradio import image_utils

    src = Image.new("RGB", (28, 36), color=(44, 55, 66))
    cache = tmp_path / "gradio_cache"
    cache.mkdir()
    download = image_utils.postprocess_image(
        src, cache_dir=str(cache), format="png"
    )
    download_path = Path(download.path)
    store = LocalHistoryStore(tmp_path / "hist")
    save_path = store.export_png(
        src, character_id="doro", seed=1, overlay=None, repo_root=REPO
    )
    assert download_path.read_bytes()[:8] == PNG_MAGIC
    assert save_path.read_bytes()[:8] == PNG_MAGIC
    d_img = Image.open(download_path)
    s_img = Image.open(save_path)
    assert d_img.size == s_img.size == src.size
    assert d_img.convert("RGB").getpixel((1, 1)) == (44, 55, 66)
    assert s_img.convert("RGB").getpixel((1, 1)) == (44, 55, 66)
