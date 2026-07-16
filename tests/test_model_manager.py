"""模型清单、校验失败不入库、下载 Token 策略。"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from dorofill.errors import ModelAssetError
from dorofill.model_manager.catalog import ModelCatalog
from dorofill.model_manager.download import (
    DownloadManager,
    should_send_hf_token,
)
from dorofill.model_manager.manager import ModelManager


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _catalog_with_asset(digest: str, filename: str = "tiny.bin") -> ModelCatalog:
    return ModelCatalog.from_dict(
        {
            "schema_version": 1,
            "assets": [
                {
                    "id": "tiny-ckpt",
                    "kind": "checkpoint",
                    "license": "test",
                    "canonical_url": "https://example.com",
                    "required_space_bytes": 16,
                    "sources": [
                        {
                            "adapter": "huggingface",
                            "endpoint": "https://huggingface.co",
                            "repo_id": "org/model",
                            "revision": "abc123",
                            "filename": filename,
                        },
                        {
                            "adapter": "huggingface",
                            "endpoint": "https://hf-mirror.com",
                            "repo_id": "org/model",
                            "revision": "abc123",
                            "filename": filename,
                            "allow_token": False,
                        },
                        {
                            "adapter": "modelscope",
                            "model_id": "org/mirror",
                            "revision": "v1",
                            "filename": filename,
                        },
                    ],
                    "sha256": digest,
                }
            ],
        }
    )


def test_placeholder_catalog_not_downloadable() -> None:
    root = Path(__file__).resolve().parents[1]
    catalog = ModelCatalog.load(root / "config" / "model_catalog.json")
    assert catalog.downloadable() == []
    asset = catalog.get("animagine-xl-4")
    assert asset is not None
    assert not asset.is_download_ready()


def test_checksum_failure_not_installed(tmp_path: Path) -> None:
    good = b"correct-bytes-for-test"
    digest = _sha(good)
    catalog = _catalog_with_asset(digest)
    mgr = ModelManager(tmp_path / "data", catalog)

    bad_src = tmp_path / "bad.bin"
    bad_src.write_bytes(b"tampered-content!!!!")

    with pytest.raises(ModelAssetError) as exc:
        mgr.import_file("tiny-ckpt", bad_src)

    assert "SHA-256" in str(exc.value) or "mismatch" in str(exc.value).lower()
    assert mgr.resolve_path("tiny-ckpt") is None
    # 正式目录应为空或不含坏文件
    ckpt_dir = tmp_path / "data" / "models" / "checkpoints"
    if ckpt_dir.exists():
        assert list(ckpt_dir.iterdir()) == []


def test_import_success_and_reuse(tmp_path: Path) -> None:
    payload = b"shared-model-bytes"
    digest = _sha(payload)
    catalog = _catalog_with_asset(digest, filename="shared.safetensors")
    mgr = ModelManager(tmp_path / "data", catalog)
    src = tmp_path / "shared.safetensors"
    src.write_bytes(payload)

    path1 = mgr.import_file("tiny-ckpt", src)
    path2 = mgr.resolve_path("tiny-ckpt")
    assert path1 == path2
    assert path1.is_file()
    assert path1.name == "shared.safetensors"


def test_register_existing_verifies_without_copy(tmp_path: Path) -> None:
    payload = b"existing-lora"
    src = tmp_path / "comfy" / "models" / "loras" / "shared.safetensors"
    src.parent.mkdir(parents=True)
    src.write_bytes(payload)
    catalog = _catalog_with_asset(_sha(payload), filename=src.name)
    catalog.assets[0].size_bytes = len(payload)
    mgr = ModelManager(tmp_path / "data", catalog)

    registered = mgr.register_existing("tiny-ckpt", src)

    assert registered == src.resolve()
    assert mgr.resolve_path("tiny-ckpt") == src.resolve()
    assert not (mgr.checkpoints_dir / src.name).exists()


def test_register_existing_rejects_wrong_sha(tmp_path: Path) -> None:
    src = tmp_path / "wrong.safetensors"
    src.write_bytes(b"wrong")
    catalog = _catalog_with_asset(_sha(b"expected"), filename=src.name)
    mgr = ModelManager(tmp_path / "data", catalog)

    with pytest.raises(ModelAssetError, match="SHA-256 mismatch"):
        mgr.register_existing("tiny-ckpt", src)
    assert mgr.resolve_path("tiny-ckpt") is None


def test_mirror_never_sends_token() -> None:
    catalog = _catalog_with_asset(_sha(b"x"))
    mirror = next(
        s
        for s in catalog.assets[0].sources
        if s.endpoint and "hf-mirror" in s.endpoint
    )
    assert mirror.allow_token is False
    assert should_send_hf_token(mirror) is False

    official = next(
        s
        for s in catalog.assets[0].sources
        if s.endpoint and "huggingface.co" in s.endpoint
    )
    assert should_send_hf_token(official) is True


def test_download_manager_skips_token_on_mirror(tmp_path: Path) -> None:
    seen: dict[str, object] = {}

    def fake_open(req, timeout=60):  # noqa: ANN001
        seen["authorization"] = req.headers.get("Authorization")
        seen["url"] = req.full_url

        class Resp:
            headers = {"Content-Length": "4"}
            status = 200

            def getcode(self) -> int:
                return 200

            def read(self, n: int = -1) -> bytes:
                if getattr(self, "_done", False):
                    return b""
                self._done = True
                return b"data"

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        return Resp()

    catalog = _catalog_with_asset(_sha(b"data"))
    mirror = next(
        s for s in catalog.assets[0].sources if "hf-mirror" in (s.endpoint or "")
    )
    mgr = DownloadManager(get_hf_token=lambda: "hf_SHOULD_NOT_SEND")
    part = tmp_path / "x.part"

    # 直接测底层：force mirror fetch via monkeypatch of urlopen in download module
    import dorofill.model_manager.download as dl

    original = dl.urlopen
    dl.urlopen = fake_open  # type: ignore[assignment]
    try:
        mgr.fetch(mirror, part)
    finally:
        dl.urlopen = original  # type: ignore[assignment]

    assert seen.get("authorization") is None
    assert "hf-mirror.com" in str(seen.get("url"))
