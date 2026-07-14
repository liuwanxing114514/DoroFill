"""中文字体解析：捆绑目录优先，否则系统回退路径。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PIL import ImageFont

from dorofill.export_config import ExportConfig

REPO_ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=16)
def _resolve_font_path_cached(
    repo_root: str,
    bundled_dir: str,
    preferred: tuple[str, ...],
    fallbacks: tuple[str, ...],
) -> str | None:
    """缓存路径探测结果，避免每次加字都扫系统字体表。"""
    root = Path(repo_root)
    bundled = root / bundled_dir
    for name in preferred:
        candidate = bundled / name
        if candidate.is_file():
            return str(candidate)
    if bundled.is_dir():
        for path in sorted(bundled.iterdir()):
            if path.suffix.lower() in {".ttf", ".otf", ".ttc"} and path.is_file():
                return str(path)
    for raw in fallbacks:
        candidate = Path(raw)
        if candidate.is_file():
            return str(candidate)
    return None


def resolve_font_path(
    config: ExportConfig, *, repo_root: Path | None = None
) -> Path | None:
    """返回可读字体路径；全部不可用时返回 None。"""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    found = _resolve_font_path_cached(
        str(root.resolve()),
        config.bundled_font_dir,
        config.preferred_font_filenames,
        config.system_font_fallbacks,
    )
    return Path(found) if found else None


@lru_cache(maxsize=32)
def _load_truetype(path_str: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path_str, size=size)


def load_font(
    config: ExportConfig,
    size: int,
    *,
    repo_root: Path | None = None,
) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    """加载字号 ``size`` 的字体；无 CJK 字体时退回 Pillow default（可能缺字）。"""
    path = resolve_font_path(config, repo_root=repo_root)
    if path is not None:
        try:
            return _load_truetype(str(path), int(size))
        except OSError:
            pass
    return ImageFont.load_default()


def font_supports_cjk(
    config: ExportConfig, *, repo_root: Path | None = None
) -> bool:
    """是否解析到 TrueType/TTC（相对 default bitmap，可排中文）。"""
    return resolve_font_path(config, repo_root=repo_root) is not None
