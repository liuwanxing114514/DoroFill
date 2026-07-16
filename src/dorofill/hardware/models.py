"""Stable, serializable contracts for Windows hardware/backend diagnostics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class BackendStatus(str, Enum):
    READY = "ready"
    AVAILABLE_UNVERIFIED = "available_unverified"
    EXPERIMENTAL = "experimental"
    SETUP_REQUIRED = "setup_required"
    UNSUPPORTED = "unsupported"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class OSFact:
    name: str
    version: str
    build: int | None
    architecture: str
    support_level: str
    reason: str


@dataclass(frozen=True, slots=True)
class GPUFact:
    device_id: str
    vendor: str
    name: str
    driver: str | None = None
    dedicated_vram_mb: int | None = None
    shared_memory_mb: int | None = None
    discrete: bool = False
    virtual: bool = False
    error_code: str | None = None


@dataclass(frozen=True, slots=True)
class RuntimeFact:
    runtime_id: str
    available: bool
    version: str | None = None
    devices: tuple[str, ...] = ()
    detail: str = ""
    error_code: str | None = None


@dataclass(frozen=True, slots=True)
class AssetFact:
    asset_id: str
    present: bool
    valid: bool | None = None
    basename: str | None = None
    error_code: str | None = None


@dataclass(frozen=True, slots=True)
class BackendCandidate:
    backend_id: str
    device_id: str | None
    status: BackendStatus
    support_level: str
    reasons: tuple[str, ...]
    setup_steps: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    error_code: str | None = None
    manual_attempt_allowed: bool = False
    dedicated_vram_mb: int | None = None
    validated: bool = False


@dataclass(frozen=True, slots=True)
class Recommendation:
    backend_id: str
    device_id: str | None
    reason: str
    risks: tuple[str, ...] = ()


@dataclass(slots=True)
class HardwareReport:
    schema_version: str
    app_version: str
    os: OSFact
    install_writable: bool
    memory_total_mb: int | None
    memory_available_mb: int | None
    model_disk_free_bytes: int | None
    gpus: list[GPUFact] = field(default_factory=list)
    runtimes: list[RuntimeFact] = field(default_factory=list)
    assets: list[AssetFact] = field(default_factory=list)
    candidates: list[BackendCandidate] = field(default_factory=list)
    recommendation: Recommendation | None = None
    last_test: dict[str, Any] | None = None
    errors: list[dict[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)
