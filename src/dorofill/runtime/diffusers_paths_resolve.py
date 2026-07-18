"""Deterministic DiffusersPaths discovery under data_root (no content hashing)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from dorofill.assets.checkpoints import DEFAULT_CHECKPOINT_CANDIDATES
from dorofill.inference.diffusers_lora import DiffusersPaths
from dorofill.models import CharacterPackage
from dorofill.ui_builtin_assets import resolve_character_base_asset

LOGGER = logging.getLogger(__name__)

# Shallow, well-known config locations only (no deep unrelated recursion).
_CONFIG_DIR_NAMES = (
    "diffusers-configs",
    "diffusers_configs",
    "configs",
)


@dataclass(frozen=True, slots=True)
class PathResolveResult:
    paths: DiffusersPaths | None
    reason: str
    candidates: tuple[str, ...] = ()


def resolve_diffusers_paths(
    *,
    data_root: Path,
    character: CharacterPackage | None = None,
    explicit: DiffusersPaths | None = None,
    saved_checkpoint: str | Path | None = None,
    saved_config_dir: str | Path | None = None,
    checkpoint_candidates: dict[str, tuple[str, ...]] | None = None,
) -> PathResolveResult:
    """Resolve checkpoint + config_dir with stable priority.

    Priority:
    1. Explicit injection
    2. Saved settings paths (both present and valid)
    3. Checkpoint via character mapping + unique matching config dir
    """
    if explicit is not None:
        ckpt = Path(explicit.checkpoint)
        cfg = Path(explicit.config_dir)
        if ckpt.is_file() and (cfg / "model_index.json").is_file():
            return PathResolveResult(
                DiffusersPaths(checkpoint=ckpt, config_dir=cfg),
                reason="explicit",
            )
        return PathResolveResult(
            None,
            reason="explicit_invalid",
            candidates=(str(ckpt.name), str(cfg.name)),
        )

    if saved_checkpoint and saved_config_dir:
        ckpt = Path(saved_checkpoint)
        cfg = Path(saved_config_dir)
        if ckpt.is_file() and (cfg / "model_index.json").is_file():
            return PathResolveResult(
                DiffusersPaths(checkpoint=ckpt, config_dir=cfg),
                reason="saved_settings",
            )

    data_root = Path(data_root)
    models_checkpoints = data_root / "models" / "checkpoints"
    checkpoint: Path | None = None
    if character is not None:
        row = resolve_character_base_asset(
            character,
            models_checkpoints_dir=models_checkpoints,
            checkpoint_candidates=checkpoint_candidates
            or DEFAULT_CHECKPOINT_CANDIDATES,
        )
        if row.ready and row.resolved_path is not None:
            checkpoint = Path(row.resolved_path)

    if checkpoint is None or not checkpoint.is_file():
        return PathResolveResult(None, reason="checkpoint_missing")

    config_hits = _find_config_dirs(data_root, checkpoint)
    if not config_hits:
        LOGGER.info(
            "diffusers config_dir not found for checkpoint basename=%s",
            checkpoint.name,
        )
        return PathResolveResult(
            None,
            reason="config_missing",
            candidates=(checkpoint.name,),
        )
    if len(config_hits) > 1:
        names = tuple(p.name for p in config_hits)
        LOGGER.warning(
            "multiple diffusers config dirs matched basename=%s candidates=%s; "
            "not auto-selecting",
            checkpoint.name,
            names,
        )
        return PathResolveResult(
            None,
            reason="config_ambiguous",
            candidates=names,
        )
    return PathResolveResult(
        DiffusersPaths(checkpoint=checkpoint, config_dir=config_hits[0]),
        reason="discovered",
        candidates=(config_hits[0].name,),
    )


def _find_config_dirs(data_root: Path, checkpoint: Path) -> list[Path]:
    """Return stably sorted matching config dirs (max depth 2 under known roots)."""
    stem = checkpoint.stem.lower()
    name = checkpoint.name.lower()
    roots: list[Path] = []
    models = data_root / "models"
    for dirname in _CONFIG_DIR_NAMES:
        roots.append(models / dirname)
    roots.append(checkpoint.parent / "diffusers-configs")
    roots.append(checkpoint.parent)

    hits: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        # Prefer direct child with model_index.json
        direct_index = root / "model_index.json"
        if direct_index.is_file():
            cand = root.resolve()
            if cand not in seen and _name_matches(root.name, stem, name):
                seen.add(cand)
                hits.append(cand)
        try:
            children = sorted(root.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for child in children:
            if not child.is_dir():
                continue
            if not (child / "model_index.json").is_file():
                continue
            if not _name_matches(child.name, stem, name):
                continue
            cand = child.resolve()
            if cand in seen:
                continue
            seen.add(cand)
            hits.append(cand)
    hits.sort(key=lambda p: str(p).lower())
    return hits


def _name_matches(dir_name: str, stem: str, filename: str) -> bool:
    low = dir_name.lower()
    if low == stem or low == filename:
        return True
    # Common mapping: animagine-xl-4.0 ↔ stable-diffusion-xl / animagine
    tokens = ("animagine", "sdxl", "stable-diffusion-xl")
    if any(t in stem for t in ("animagine", "sdxl")) and any(t in low for t in tokens):
        # Only accept when a single such mapping is expected; still counted as match.
        return True
    if stem and stem in low:
        return True
    return False
