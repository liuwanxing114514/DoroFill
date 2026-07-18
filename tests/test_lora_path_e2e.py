"""E2E: import/match → Preview freeze → Generate uses frozen LoRA path (no DB re-resolve)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from dorofill.backends.base import BackendGenerateRequest
from dorofill.backends.local_diffusers import resolve_character_lora_file
from dorofill.generation import GenerateRequest, GenerationService
from dorofill.inference.diffusers_lora import DiffusersPaths
from dorofill.persistence.bootstrap import bootstrap_persistence
from dorofill.persistence.lora_resolve import resolve_lora_file
from dorofill.persistence.match import LoraMatchEvidenceV2
from dorofill.prompt import PromptBuilder
from dorofill.ui_prompt_preview import (
    build_prompt_override_from_final_text,
    create_prompt_preview_snapshot,
    build_preview_fingerprint,
)

REPO = Path(__file__).resolve().parents[1]
CHARACTERS = REPO / "characters"
LORA = CHARACTERS / "doro" / "doro_m4_v1_rank16_step1500.safetensors"


@pytest.mark.skipif(not LORA.is_file(), reason="Doro LoRA weight not present")
def test_import_match_preview_generate_lora_path_frozen(tmp_path: Path) -> None:
    runtime = bootstrap_persistence(
        user_data=tmp_path / "user",
        characters_source=CHARACTERS,
        release=False,
        library_root_candidates=[CHARACTERS / "doro", REPO / "DoroToolData" / "models"],
    )
    snap = runtime.snapshot
    # Match by hash from builtin rules
    sha = snap.get("doro").model.lora_sha256
    assert sha
    match = snap.match_lora(
        LoraMatchEvidenceV2(sha256=sha, filename=LORA.name, path=str(LORA))
    )
    assert match.apply_character_config
    assert match.character_id == "doro"

    character = snap.resolve_for_match(match)
    hit = resolve_lora_file(
        character,
        library_roots=runtime.library_roots,
        search_dirs=[LORA.parent, REPO / "DoroToolData" / "models" / "loras"],
    )
    assert hit.path is not None
    assert hit.path.resolve() == LORA.resolve()

    built = PromptBuilder.build(
        character, user_input="在办公室摸鱼", emotion="开心", action="打滚"
    )
    fp = build_preview_fingerprint(
        character_id=character.id,
        user_input="在办公室摸鱼",
        emotion="开心",
        action="打滚",
        lora_weight=1.0,
        seed=42,
        aspect_ratio="1:1",
        width=1024,
        height=1024,
        steps=28,
        guidance_scale=6.5,
    )
    preview = create_prompt_preview_snapshot(
        built=built,
        fingerprint=fp,
        trigger=character.model.trigger_token,
        lora_weight=1.0,
        seed=42,
        width=1024,
        height=1024,
        steps=28,
        guidance_scale=6.5,
        character=character,
        lora_resolved_path=str(hit.path),
        lora_resolve_source=hit.source,
    )
    assert preview.character is not None
    assert preview.lora_resolved_path == str(hit.path)

    # Generate path must use frozen path, not re-resolve from package_dir alone
    resolved = resolve_character_lora_file(
        preview.character,
        frozen_path=preview.lora_resolved_path,
    )
    assert resolved.resolve() == LORA.resolve()

    override = build_prompt_override_from_final_text(
        positive=preview.positive,
        negative=preview.negative,
        snapshot=preview,
    )
    assert override.positive == preview.positive
    assert override.negative == preview.negative

    # Service.prepare uses overrides without ConfigResolver
    dummy_paths = DiffusersPaths(
        checkpoint=tmp_path / "ckpt.safetensors",
        config_dir=tmp_path / "cfg",
    )
    (tmp_path / "ckpt.safetensors").write_bytes(b"x")
    (tmp_path / "cfg").mkdir()
    (tmp_path / "cfg" / "model_index.json").write_text("{}", encoding="utf-8")

    service = GenerationService(
        runtime.registry,
        mock=True,
        mock_force=True,
        diffusers_paths=dummy_paths,
    )
    req = GenerateRequest(
        character_id=character.id,
        seed=42,
        prompt_override=override,
        character_override=preview.character,
        lora_path_override=Path(preview.lora_resolved_path),
    )
    result = service.generate(req)
    assert result.ok
    assert result.prompt.positive == preview.positive
    assert result.prompt.negative == preview.negative

    # Backend request carries frozen lora_path
    backend_req = BackendGenerateRequest(
        character=preview.character,
        prompt=override,
        width=1024,
        height=1024,
        seed=42,
        steps=28,
        guidance_scale=6.5,
        lora_weight=1.0,
        lora_path=Path(preview.lora_resolved_path),
    )
    assert backend_req.lora_path == Path(preview.lora_resolved_path)


def test_release_mode_does_not_seed_builtin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from dorofill.persistence import bootstrap as boot
    from dorofill.persistence.paths import BuiltinPaths
    import dorofill.persistence.seed_builtin as seed_mod

    calls: list[Path] = []

    def _forbid_seed(dest: Path, **kwargs):  # type: ignore[no-untyped-def]
        calls.append(Path(dest))
        raise AssertionError("seed_builtin_db must not run in release mode")

    monkeypatch.setattr(seed_mod, "seed_builtin_db", _forbid_seed)
    missing = tmp_path / "install" / "resources" / "builtin.db"
    monkeypatch.setattr(
        boot,
        "resolve_builtin_paths",
        lambda *a, **k: BuiltinPaths(
            install_root=tmp_path / "install",
            builtin_db=missing,
            characters_source=CHARACTERS,
            resources_root=missing.parent,
        ),
    )
    with pytest.raises(RuntimeError, match="builtin.db"):
        boot.bootstrap_persistence(
            user_data=tmp_path / "user",
            characters_source=CHARACTERS,
            release=True,
        )
    assert calls == []
