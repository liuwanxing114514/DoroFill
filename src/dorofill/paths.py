"""Development and frozen-install path resolution for DoroFill."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class InstallLayout:
    root: Path

    @property
    def builtin_characters(self) -> Path:
        return self.root / "characters" / "builtin"

    @property
    def installed_characters(self) -> Path:
        return self.root / "characters" / "installed"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def state(self) -> Path:
        return self.root / "state"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def outputs(self) -> Path:
        return self.root / "outputs"

    def ensure_writable_dirs(self) -> None:
        for path in (
            self.builtin_characters,
            self.installed_characters,
            self.models / "checkpoints",
            self.models / "loras",
            self.root / "packages",
            self.state,
            self.logs,
            self.outputs,
        ):
            path.mkdir(parents=True, exist_ok=True)


def resolve_install_root(explicit: str | Path | None = None) -> Path:
    """Resolve without depending on the process working directory."""
    if explicit is not None:
        return Path(explicit).expanduser().resolve()
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def layout_for(explicit: str | Path | None = None) -> InstallLayout:
    return InstallLayout(resolve_install_root(explicit))
