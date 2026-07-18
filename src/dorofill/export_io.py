"""无水印 PNG / 循环 GIF / 本地历史 ZIP（本机目录、会话隔离）。

加字与导出为 CPU 路径，不占用 GenerationService 的生成锁；
Gradio 生成队列仍默认 concurrency=1，导出与排队策略分开理解即可。
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from PIL import Image

from dorofill.export_config import ExportConfig, load_export_config
from dorofill.text_overlay import TextOverlayRequest, apply_text_overlay

# 产品硬约束：永不启用水印（配置里 watermark 也必须为 false）。
WATERMARK_ENABLED = False

_SAFE_TOKEN = re.compile(r"[^A-Za-z0-9._-]+")


def _is_under_session(path: Path, session_dir: Path) -> bool:
    try:
        path.resolve().relative_to(session_dir.resolve())
        return True
    except ValueError:
        return False


def _safe_token(value: str, *, fallback: str = "item") -> str:
    cleaned = _SAFE_TOKEN.sub("_", (value or "").strip())
    cleaned = cleaned.strip("._") or fallback
    return cleaned[:64]


def resize_max_side(image: Image.Image, max_side: int | None) -> Image.Image:
    if max_side is None or max_side <= 0:
        return image
    w, h = image.size
    longest = max(w, h)
    if longest <= max_side:
        return image
    scale = max_side / float(longest)
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return image.resize(new_size, Image.Resampling.LANCZOS)


def make_stamp(when: datetime | None = None) -> str:
    """稳定、文件系统安全的时间戳（UTC）。"""
    dt = when or datetime.now(timezone.utc)
    return dt.strftime("%Y%m%dT%H%M%SZ")


def format_export_name(pattern: str, **fields: object) -> str:
    safe = {k: _safe_token(str(v)) for k, v in fields.items()}
    try:
        return pattern.format(**safe)
    except KeyError as exc:
        raise ValueError(f"export name pattern missing field: {exc}") from exc


@dataclass(frozen=True, slots=True)
class ExportArtifacts:
    png_path: Path | None = None
    gif_path: Path | None = None
    zip_path: Path | None = None


class LocalHistoryStore:
    """仅本机会话目录；ZIP 只打包本 session_dir，不混入其他会话。"""

    def __init__(
        self,
        root: Path,
        *,
        session_id: str | None = None,
        config: ExportConfig | None = None,
    ) -> None:
        self.config = config or load_export_config()
        if self.config.watermark or WATERMARK_ENABLED:
            raise RuntimeError("watermark exports are forbidden")
        self.session_id = session_id or uuid4().hex
        self.root = Path(root)
        self.session_dir = self.root / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)

    def prepare_image(
        self,
        image: Image.Image,
        overlay: TextOverlayRequest | None = None,
        *,
        repo_root: Path | None = None,
    ) -> Image.Image:
        req = overlay or TextOverlayRequest()
        return apply_text_overlay(
            image, req, config=self.config, repo_root=repo_root
        )

    def export_png(
        self,
        image: Image.Image,
        *,
        character_id: str,
        seed: int,
        stamp: str | None = None,
        overlay: TextOverlayRequest | None = None,
        repo_root: Path | None = None,
        prepared: Image.Image | None = None,
    ) -> Path:
        stamped = stamp or make_stamp()
        rgb = prepared or self.prepare_image(image, overlay, repo_root=repo_root)
        rgb = resize_max_side(rgb.convert("RGB"), self.config.png_max_side)
        name = format_export_name(
            self.config.png_name_pattern,
            character_id=character_id,
            stamp=stamped,
            seed=seed,
        )
        path = self.session_dir / name
        rgb.save(path, format="PNG", optimize=self.config.png_optimize)
        return path

    def export_gif(
        self,
        image: Image.Image,
        *,
        character_id: str,
        seed: int,
        stamp: str | None = None,
        overlay: TextOverlayRequest | None = None,
        repo_root: Path | None = None,
        prepared: Image.Image | None = None,
        frame_count: int | None = None,
        frame_duration_ms: int | None = None,
        loop: int | None = None,
    ) -> Path:
        stamped = stamp or make_stamp()
        rgb = prepared or self.prepare_image(image, overlay, repo_root=repo_root)
        rgb = resize_max_side(rgb.convert("RGB"), self.config.gif_max_side)
        frames_n = max(1, int(frame_count or self.config.gif_frame_count))
        duration = int(frame_duration_ms or self.config.gif_frame_duration_ms)
        loop_v = int(self.config.gif_loop if loop is None else loop)

        # Pillow 会把完全相同的帧合并；角点写入可区分色以保留配置中的 frame_count。
        frames: list[Image.Image] = []
        for i in range(frames_n):
            frame = rgb.copy()
            frame.putpixel((0, 0), (i % 256, (i * 3) % 256, (i * 7) % 256))
            frames.append(
                frame.quantize(
                    colors=self.config.gif_colors,
                    method=Image.Quantize.MEDIANCUT,
                    dither=Image.Dither.NONE,
                )
            )

        name = format_export_name(
            self.config.gif_name_pattern,
            character_id=character_id,
            stamp=stamped,
            seed=seed,
        )
        path = self.session_dir / name
        frames[0].save(
            path,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=duration,
            loop=loop_v,
            optimize=False,
            disposal=2,
        )
        return path

    def list_recent_images(self, *, limit: int = 8) -> list[Image.Image]:
        """Return newest PNG previews from this session for the history strip."""
        pngs = sorted(
            (
                path
                for path in self.session_dir.iterdir()
                if path.is_file() and path.suffix.lower() == ".png"
            ),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        images: list[Image.Image] = []
        for path in pngs[: max(0, limit)]:
            try:
                with Image.open(path) as handle:
                    images.append(handle.convert("RGB").copy())
            except OSError:
                continue
        return images

    def export_zip(
        self,
        *,
        character_id: str,
        seed: int,
        stamp: str | None = None,
        members: list[Path] | None = None,
    ) -> Path:
        """打包本会话文件。未指定 members 时打包 session_dir 内非 zip 文件。"""
        stamped = stamp or make_stamp()
        name = format_export_name(
            self.config.zip_name_pattern,
            character_id=character_id,
            stamp=stamped,
            seed=seed,
        )
        zip_path = self.session_dir / name
        session_resolved = self.session_dir.resolve()

        if members is None:
            candidates = [
                p
                for p in sorted(self.session_dir.iterdir())
                if p.is_file() and p.suffix.lower() != ".zip"
            ]
        else:
            candidates = list(members)

        selected: list[Path] = []
        for path in candidates:
            resolved = path.resolve()
            if not resolved.is_file():
                continue
            # 禁止打入其他会话目录中的临时文件。
            if not _is_under_session(resolved, session_resolved):
                raise ValueError(
                    f"refusing to zip file outside session dir: {path}"
                )
            selected.append(resolved)

        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for path in selected:
                zf.write(path, arcname=path.name)
        return zip_path

    def export_bundle(
        self,
        image: Image.Image,
        *,
        character_id: str,
        seed: int,
        overlay: TextOverlayRequest | None = None,
        repo_root: Path | None = None,
        include_png: bool = True,
        include_gif: bool = True,
        include_zip: bool = True,
    ) -> ExportArtifacts:
        """一次加字，再按需写出 PNG/GIF/ZIP，避免重复渲染。"""
        stamp = make_stamp()
        prepared = self.prepare_image(image, overlay, repo_root=repo_root)
        png_path = None
        gif_path = None
        if include_png:
            png_path = self.export_png(
                image,
                character_id=character_id,
                seed=seed,
                stamp=stamp,
                prepared=prepared,
            )
        if include_gif:
            gif_path = self.export_gif(
                image,
                character_id=character_id,
                seed=seed,
                stamp=stamp,
                prepared=prepared,
            )
        zip_path = None
        if include_zip:
            members = [p for p in (png_path, gif_path) if p is not None]
            zip_path = self.export_zip(
                character_id=character_id,
                seed=seed,
                stamp=stamp,
                members=members,
            )
        return ExportArtifacts(png_path=png_path, gif_path=gif_path, zip_path=zip_path)


def read_gif_meta(path: Path) -> dict[str, object]:
    """读取 GIF 循环与帧信息（验收用）。"""
    with Image.open(path) as img:
        n_frames = int(getattr(img, "n_frames", 1) or 1)
        durations: list[int] = []
        for index in range(n_frames):
            img.seek(index)
            durations.append(int(img.info.get("duration") or 0))
        loop = img.info.get("loop")
        return {
            "frames": n_frames,
            "durations_ms": durations,
            "loop": 0 if loop is None else int(loop),
            "size": img.size,
        }


def image_to_png_bytes(image: Image.Image, *, optimize: bool = True) -> bytes:
    buf = io.BytesIO()
    image.convert("RGB").save(buf, format="PNG", optimize=optimize)
    return buf.getvalue()
