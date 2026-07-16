"""可信模型清单（对齐 RUNTIME_AND_MODELS §7）。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PLACEHOLDER_RE = re.compile(r"^REPLACE_WITH_", re.IGNORECASE)


def _is_placeholder(value: str | None) -> bool:
    if value is None or not str(value).strip():
        return True
    return bool(PLACEHOLDER_RE.match(str(value).strip()))


class AssetSource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    adapter: Literal["huggingface", "modelscope"]
    endpoint: str | None = None
    repo_id: str | None = None
    model_id: str | None = None
    revision: str
    filename: str
    allow_token: bool = True

    def is_complete(self) -> bool:
        if _is_placeholder(self.revision) or _is_placeholder(self.filename):
            return False
        if self.adapter == "huggingface":
            if _is_placeholder(self.repo_id) or not self.repo_id:
                return False
            # Mirror：强制 allow_token=False（清单可省略，加载时规范化）
            return True
        if self.adapter == "modelscope":
            return bool(self.model_id) and not _is_placeholder(self.model_id)
        return False


class TrustedAsset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    kind: Literal["checkpoint", "lora", "other"]
    license: str = ""
    canonical_url: str = ""
    required_space_bytes: int = 0
    size_bytes: int | None = None
    sources: list[AssetSource] = Field(default_factory=list)
    sha256: str

    def is_download_ready(self) -> bool:
        """未填完整 sha256/revision/filename 的资产不得进一键下载。"""
        if _is_placeholder(self.sha256) or len(self.sha256.strip()) < 64:
            return False
        return any(src.is_complete() for src in self.sources)

    def complete_sources(self) -> list[AssetSource]:
        return [s for s in self.sources if s.is_complete()]

    @field_validator("id")
    @classmethod
    def _id_ok(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("asset id must be non-empty")
        return value.strip()

    @model_validator(mode="after")
    def _normalize_mirror_token(self) -> TrustedAsset:
        for src in self.sources:
            if (
                src.adapter == "huggingface"
                and src.endpoint
                and "hf-mirror.com" in src.endpoint.lower()
            ):
                src.allow_token = False
        return self


class ModelCatalog(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    assets: list[TrustedAsset] = Field(default_factory=list)

    def get(self, asset_id: str) -> TrustedAsset | None:
        for asset in self.assets:
            if asset.id == asset_id:
                return asset
        return None

    def downloadable(self) -> list[TrustedAsset]:
        return [a for a in self.assets if a.is_download_ready()]

    @classmethod
    def load(cls, path: Path) -> ModelCatalog:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls.model_validate(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelCatalog:
        return cls.model_validate(data)
