"""多源下载适配：HF 官方 → HF-Mirror → ModelScope（独立，不伪装 HF_ENDPOINT）。"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from dorofill.model_manager.catalog import AssetSource

LOGGER = logging.getLogger(__name__)

HF_OFFICIAL = "https://huggingface.co"


@dataclass(frozen=True, slots=True)
class DownloadProgress:
    bytes_done: int
    bytes_total: int | None


ProgressCallback = Callable[[DownloadProgress], None]


class DownloadError(Exception):
    pass


def resolve_download_url(source: AssetSource) -> str:
    if source.adapter == "huggingface":
        endpoint = (source.endpoint or HF_OFFICIAL).rstrip("/")
        repo = source.repo_id or ""
        rev = source.revision
        filename = source.filename
        return f"{endpoint}/{repo}/resolve/{rev}/{filename}"
    if source.adapter == "modelscope":
        # ModelScope OpenAPI 文件直链（独立适配器，不是 HF_ENDPOINT）
        model_id = quote(source.model_id or "", safe="")
        rev = quote(source.revision, safe="")
        filepath = quote(source.filename, safe="")
        return (
            "https://www.modelscope.cn/api/v1/models/"
            f"{model_id}/repo?Revision={rev}&FilePath={filepath}"
        )
    raise DownloadError(f"unknown adapter: {source.adapter}")


def should_send_hf_token(source: AssetSource) -> bool:
    """HF-Mirror 永不发送 Token；仅官方且 allow_token 时发送。"""
    if source.adapter != "huggingface":
        return False
    if not source.allow_token:
        return False
    endpoint = (source.endpoint or HF_OFFICIAL).lower()
    if "hf-mirror.com" in endpoint:
        return False
    if "huggingface.co" not in endpoint:
        # 自定义 HTTPS 端点：默认不带 Token（RUNTIME §8）
        return False
    return True


def download_resumable(
    url: str,
    dest: Path,
    *,
    token: str | None = None,
    send_token: bool = False,
    chunk_size: int = 1024 * 256,
    progress: ProgressCallback | None = None,
    opener: Callable[..., object] | None = None,
) -> Path:
    """断点续传到 ``dest``（通常为 ``*.part`` 临时文件）。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.is_file() else 0

    headers: dict[str, str] = {"User-Agent": "DoroFill/0.3"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"
    if send_token and token:
        headers["Authorization"] = f"Bearer {token}"

    req = Request(url, headers=headers, method="GET")
    open_fn = opener or urlopen
    try:
        resp = open_fn(req, timeout=60)
    except HTTPError as exc:
        # 416：已完整；其它错误上抛（不带 Token）
        if exc.code == 416 and existing > 0:
            return dest
        raise DownloadError(f"download HTTP {exc.code}") from None
    except URLError as exc:
        raise DownloadError(f"download unreachable: {exc.reason}") from None

    with resp:  # type: ignore[union-attr]
        total_header = resp.headers.get("Content-Length")
        total: int | None = int(total_header) + existing if total_header else None
        # 若服务器忽略 Range 返回 200，覆盖重写
        status = getattr(resp, "status", None) or resp.getcode()
        mode = "ab" if status == 206 else "wb"
        if mode == "wb":
            existing = 0
            total = int(total_header) if total_header else None

        done = existing
        with dest.open(mode) as fh:
            while True:
                chunk = resp.read(chunk_size)
                if not chunk:
                    break
                fh.write(chunk)
                done += len(chunk)
                if progress:
                    progress(DownloadProgress(bytes_done=done, bytes_total=total))

    return dest


class DownloadManager:
    """按源适配器拉取文件；HF Token 仅在允许时附加。"""

    def __init__(
        self,
        *,
        get_hf_token: Callable[[], str | None] | None = None,
    ) -> None:
        self._get_hf_token = get_hf_token or (lambda: None)

    def fetch(
        self,
        source: AssetSource,
        dest_part: Path,
        *,
        progress: ProgressCallback | None = None,
    ) -> Path:
        if not source.is_complete():
            raise DownloadError("source metadata incomplete; not eligible for download")
        url = resolve_download_url(source)
        send = should_send_hf_token(source)
        token = self._get_hf_token() if send else None
        if send and not token:
            LOGGER.info(
                "HF official download without token (public repo or unset)"
            )
        # Mirror：保证 token 为 None 传入
        if not send:
            token = None
        LOGGER.info(
            "downloading via %s endpoint=%s file=%s send_token=%s",
            source.adapter,
            source.endpoint or source.model_id,
            source.filename,
            bool(token),
        )
        return download_resumable(
            url,
            dest_part,
            token=token,
            send_token=bool(token),
            progress=progress,
        )
