"""Unified LoRA file resolution for match / Preview / Generate.

Priority:
1. Explicit absolute path (frozen at Preview)
2. lora_profiles path_abs_last / root_id + path_rel (caller supplies)
3. package_dir / model.lora_path
4. Each library_root / models/loras / basename
5. Each search_dir / basename
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dorofill.models import CharacterPackage


@dataclass(frozen=True, slots=True)
class LoraResolveResult:
    path: Path | None
    source: str
    basename: str


def lora_basename(character: CharacterPackage) -> str:
    rel = (character.model.lora_path or "").strip()
    name = (character.model.lora_weight_name or "").strip() or rel
    return Path(name).name if name else ""


def resolve_lora_file(
    character: CharacterPackage,
    *,
    frozen_path: str | Path | None = None,
    profile_path: str | Path | None = None,
    library_roots: list[Path] | None = None,
    search_dirs: list[Path] | None = None,
) -> LoraResolveResult:
    basename = lora_basename(character)
    if frozen_path:
        p = Path(frozen_path)
        if p.is_file():
            return LoraResolveResult(p.resolve(), "frozen_preview", basename or p.name)
    if profile_path:
        p = Path(profile_path)
        if p.is_file():
            return LoraResolveResult(p.resolve(), "lora_profile", basename or p.name)

    rel = (character.model.lora_path or "").strip()
    package_dir = (character.package_dir or "").strip()
    if package_dir and rel:
        candidate = Path(package_dir) / rel
        if candidate.is_file():
            return LoraResolveResult(
                candidate.resolve(), "character_package", basename or candidate.name
            )

    if not basename:
        return LoraResolveResult(None, "missing", "")

    for root in library_roots or []:
        for sub in (
            Path(root) / basename,
            Path(root) / "loras" / basename,
            Path(root) / "models" / "loras" / basename,
        ):
            if sub.is_file():
                return LoraResolveResult(sub.resolve(), "library_root", basename)

    for directory in search_dirs or []:
        candidate = Path(directory) / basename
        if candidate.is_file():
            return LoraResolveResult(candidate.resolve(), "search_dir", basename)

    return LoraResolveResult(None, "missing", basename)
