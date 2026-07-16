"""模型管理：空间检查、多源下载、SHA-256、手动导入、多角色复用。"""

from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from dorofill.errors import ModelAssetError
from dorofill.model_manager.catalog import ModelCatalog, TrustedAsset
from dorofill.model_manager.checksum import sha256_file, verify_sha256
from dorofill.model_manager.download import DownloadManager, ProgressCallback
from dorofill.runtime.detect import free_disk_bytes

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LocalAssetRecord:
    asset_id: str
    path: str
    sha256: str
    filename: str


class ModelManager:
    """程序 / 基础模型 / 角色包分离目录下的模型索引。

    布局::

        data_root/
          models/
            checkpoints/
            loras/
          downloads/   # 临时与失败文件
          index.json   # 本地已校验资产索引（无 API Key）
    """

    def __init__(
        self,
        data_root: Path,
        catalog: ModelCatalog,
        *,
        downloader: DownloadManager | None = None,
        get_hf_token: Callable[[], str | None] | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        self.catalog = catalog
        self.models_dir = self.data_root / "models"
        self.checkpoints_dir = self.models_dir / "checkpoints"
        self.loras_dir = self.models_dir / "loras"
        self.downloads_dir = self.data_root / "packages" / "downloads"
        self.state_dir = self.data_root / "state"
        self.index_path = self.state_dir / "model_index.json"
        self.downloader = downloader or DownloadManager(get_hf_token=get_hf_token)
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        for d in (
            self.checkpoints_dir,
            self.loras_dir,
            self.downloads_dir,
            self.state_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def _load_index(self) -> dict[str, LocalAssetRecord]:
        if not self.index_path.is_file():
            return {}
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        out: dict[str, LocalAssetRecord] = {}
        for item in raw.get("assets", []):
            rec = LocalAssetRecord(
                asset_id=item["asset_id"],
                path=item["path"],
                sha256=item["sha256"],
                filename=item["filename"],
            )
            out[rec.asset_id] = rec
        return out

    def _save_index(self, index: dict[str, LocalAssetRecord]) -> None:
        payload = {
            "assets": [
                {
                    "asset_id": r.asset_id,
                    "path": r.path,
                    "sha256": r.sha256,
                    "filename": r.filename,
                }
                for r in index.values()
            ]
        }
        tmp = self.index_path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, self.index_path)

    def resolve_path(self, asset_id: str) -> Path | None:
        index = self._load_index()
        rec = index.get(asset_id)
        if rec is None:
            return None
        path = Path(rec.path)
        if not path.is_file():
            return None
        return path

    def list_records(self) -> list[LocalAssetRecord]:
        """Return the stable local index for the asset-management UI."""
        return [self._load_index()[key] for key in sorted(self._load_index())]

    def revalidate(self, asset_id: str) -> LocalAssetRecord:
        index = self._load_index()
        record = index.get(asset_id)
        if record is None:
            raise ModelAssetError(f"asset is not registered: {asset_id}")
        asset = self.catalog.get(asset_id)
        if asset is None:
            raise ModelAssetError(f"asset not in trusted catalog: {asset_id}")
        path = Path(record.path)
        if not path.is_file():
            raise ModelAssetError(f"registered file missing: {path}")
        if asset.size_bytes is not None and path.stat().st_size != asset.size_bytes:
            raise ModelAssetError(f"size mismatch for {asset_id}")
        actual = sha256_file(path)
        if actual != asset.sha256.lower():
            raise ModelAssetError(f"SHA-256 mismatch for {asset_id}")
        return record

    def remove(
        self,
        asset_id: str,
        *,
        referenced_by: tuple[str, ...] = (),
        confirm_delete_managed: bool = False,
    ) -> None:
        """Remove a managed copy or unregister an external file.

        External files are never deleted. Managed files require an explicit
        confirmation and a containment check under this install's models root.
        """
        if referenced_by:
            raise ModelAssetError(
                f"asset {asset_id} is referenced by: {', '.join(referenced_by)}"
            )
        index = self._load_index()
        record = index.get(asset_id)
        if record is None:
            raise ModelAssetError(f"asset is not registered: {asset_id}")
        path = Path(record.path).resolve()
        models_root = self.models_dir.resolve()
        managed = False
        try:
            path.relative_to(models_root)
            managed = True
        except ValueError:
            pass
        if managed:
            if not confirm_delete_managed:
                raise ModelAssetError("managed copy deletion requires confirmation")
            if path.is_file():
                path.unlink()
        del index[asset_id]
        self._save_index(index)

    def list_downloadable(self) -> list[TrustedAsset]:
        return self.catalog.downloadable()

    def target_dir_for(self, asset: TrustedAsset) -> Path:
        if asset.kind == "checkpoint":
            return self.checkpoints_dir
        if asset.kind == "lora":
            return self.loras_dir
        return self.models_dir / "other"

    def ensure_asset(
        self,
        asset_id: str,
        *,
        progress: ProgressCallback | None = None,
    ) -> Path:
        """若本地已有则复用；否则按 HF → Mirror → ModelScope 下载校验。"""
        existing = self.resolve_path(asset_id)
        if existing is not None:
            return existing

        asset = self.catalog.get(asset_id)
        if asset is None:
            raise ModelAssetError(f"asset not in trusted catalog: {asset_id}")
        if not asset.is_download_ready():
            raise ModelAssetError(
                f"asset {asset_id} metadata incomplete; "
                "excluded from one-click download — use manual import "
                "after verifying sha256/revision/filename"
            )

        self._check_space(asset)
        last_error: Exception | None = None
        sources = sort_sources_hf_first(asset).complete_sources()
        for source in sources:
            part = self.downloads_dir / f"{asset.id}.{source.adapter}.part"
            try:
                self.downloader.fetch(source, part, progress=progress)
                return self._finalize_download(asset, part)
            except Exception as exc:  # noqa: BLE001 — 源失败则换下一源
                last_error = exc
                LOGGER.warning(
                    "source %s failed for %s: %s",
                    source.adapter,
                    asset_id,
                    type(exc).__name__,
                )
                continue
        raise ModelAssetError(
            f"all download sources failed for {asset_id}: {last_error}"
        )

    def import_file(
        self,
        asset_id: str,
        src: Path,
        *,
        expected_sha256: str | None = None,
    ) -> Path:
        """手动导入；校验失败不进入正式模型目录。"""
        asset = self.catalog.get(asset_id)
        if asset is None:
            raise ModelAssetError(f"asset not in trusted catalog: {asset_id}")
        src = Path(src)
        if not src.is_file():
            raise ModelAssetError(f"import source missing: {src}")

        expected = (expected_sha256 or asset.sha256).strip().lower()
        if not expected or expected.startswith("replace_"):
            raise ModelAssetError(
                f"cannot import {asset_id}: no verified sha256 in catalog"
            )

        if asset.size_bytes is not None and src.stat().st_size != asset.size_bytes:
            raise ModelAssetError(
                f"size mismatch for {asset_id}: expected {asset.size_bytes} bytes, "
                f"got {src.stat().st_size}; file NOT installed"
            )

        # 先拷到 downloads 临时区校验
        with tempfile.NamedTemporaryFile(
            dir=self.downloads_dir, delete=False, suffix=".import"
        ) as tmp:
            tmp_path = Path(tmp.name)
        try:
            shutil.copy2(src, tmp_path)
            if not verify_sha256(tmp_path, expected):
                actual = sha256_file(tmp_path)
                raise ModelAssetError(
                    f"SHA-256 mismatch for {asset_id}: "
                    f"expected {expected[:12]}… got {actual[:12]}…; "
                    "file NOT installed into models/"
                )
            return self._install_verified(asset, tmp_path, digest=expected)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def register_existing(self, asset_id: str, src: Path) -> Path:
        """校验并登记已有模型文件，不复制、不移动用户资产。"""
        asset = self.catalog.get(asset_id)
        if asset is None:
            raise ModelAssetError(f"asset not in trusted catalog: {asset_id}")
        src = Path(src)
        if not src.is_file():
            raise ModelAssetError(f"existing asset missing: {src}")
        expected = asset.sha256.strip().lower()
        if not expected or expected.startswith("replace_"):
            raise ModelAssetError(
                f"cannot verify {asset_id}: no verified sha256 in catalog"
            )
        if asset.size_bytes is not None and src.stat().st_size != asset.size_bytes:
            raise ModelAssetError(
                f"size mismatch for {asset_id}: expected {asset.size_bytes} bytes, "
                f"got {src.stat().st_size}"
            )
        if not verify_sha256(src, expected):
            actual = sha256_file(src)
            raise ModelAssetError(
                f"SHA-256 mismatch for {asset_id}: expected {expected[:12]}… "
                f"got {actual[:12]}…; existing file NOT registered"
            )
        self._index_put(asset.id, src, expected, src.name)
        return src.resolve()

    def _finalize_download(self, asset: TrustedAsset, part: Path) -> Path:
        if not part.is_file():
            raise ModelAssetError("download part missing")
        if asset.required_space_bytes and part.stat().st_size <= 0:
            raise ModelAssetError("downloaded file empty")
        if not verify_sha256(part, asset.sha256):
            actual = sha256_file(part)
            # 坏文件留在 downloads，不进正式目录
            bad = self.downloads_dir / f"{asset.id}.bad"
            part.replace(bad)
            raise ModelAssetError(
                f"SHA-256 mismatch for {asset.id}: "
                f"got {actual[:16]}…; file left in downloads/ and NOT installed"
            )
        return self._install_verified(asset, part, digest=asset.sha256.lower())

    def _install_verified(
        self, asset: TrustedAsset, verified_file: Path, *, digest: str
    ) -> Path:
        dest_dir = self.target_dir_for(asset)
        dest_dir.mkdir(parents=True, exist_ok=True)
        # 使用清单 filename（完整源中的第一个）作为规范名，便于多角色复用同一文件
        filename = next(
            (s.filename for s in asset.complete_sources()),
            verified_file.name,
        )
        dest = dest_dir / filename
        if dest.exists():
            # 已存在且哈希一致 → 直接复用索引
            if verify_sha256(dest, digest):
                verified_file.unlink(missing_ok=True)
                self._index_put(asset.id, dest, digest, filename)
                return dest
            raise ModelAssetError(
                f"destination exists with different content: {dest}"
            )
        os.replace(verified_file, dest)
        self._index_put(asset.id, dest, digest, filename)
        return dest

    def _index_put(
        self, asset_id: str, path: Path, digest: str, filename: str
    ) -> None:
        index = self._load_index()
        index[asset_id] = LocalAssetRecord(
            asset_id=asset_id,
            path=str(path.resolve()),
            sha256=digest.lower(),
            filename=filename,
        )
        self._save_index(index)

    def _check_space(self, asset: TrustedAsset) -> None:
        need = int(asset.required_space_bytes or 0)
        if need <= 0:
            return
        free = free_disk_bytes(self.data_root)
        # 预留一点余量
        if free < need + 64 * 1024 * 1024:
            raise ModelAssetError(
                f"insufficient disk space for {asset.id}: "
                f"need ~{need} bytes, free {free}"
            )


def sort_sources_hf_first(asset: TrustedAsset) -> TrustedAsset:
    """确保下载顺序：官方 HF → Mirror → ModelScope。"""

    def rank(adapter: str, endpoint: str | None) -> int:
        if adapter == "huggingface":
            ep = (endpoint or "").lower()
            if "hf-mirror" in ep:
                return 1
            return 0
        if adapter == "modelscope":
            return 2
        return 9

    asset.sources.sort(key=lambda s: rank(s.adapter, s.endpoint))
    return asset
