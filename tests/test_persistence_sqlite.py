"""SQLite persistence: paths, schema, overrides, resolver, match, safe mode."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from dorofill.persistence.bootstrap import bootstrap_persistence
from dorofill.persistence.connection import (
    DatabaseKind,
    SchemaTooNewError,
    backup_database,
    connect,
    get_user_version,
    set_user_version,
)
from dorofill.persistence.match import LoraMatchEvidenceV2
from dorofill.persistence.overrides import (
    add_override,
    apply_character_overrides,
    load_overrides,
    restore_defaults,
)
from dorofill.persistence.paths import resolve_user_data_paths
from dorofill.persistence.resolver import ConfigResolver
from dorofill.persistence.schema import migrate_user_db, verify_builtin_db
from dorofill.persistence.seed_builtin import seed_builtin_db
from dorofill.prompt import PromptBuilder
from dorofill.registry import CharacterRegistry

REPO = Path(__file__).resolve().parents[1]
CHARACTERS = REPO / "characters"


@pytest.fixture()
def user_root(tmp_path: Path) -> Path:
    root = tmp_path / "DoroFillUser"
    root.mkdir()
    return root


@pytest.fixture()
def builtin_db(tmp_path: Path) -> Path:
    dest = tmp_path / "builtin.db"
    seed_builtin_db(dest, characters_root=CHARACTERS)
    return dest


def test_seed_builtin_and_prompt_parity(builtin_db: Path) -> None:
    verify_builtin_db(builtin_db)
    # JSON gold
    raw = json.loads((CHARACTERS / "doro" / "character.json").read_text(encoding="utf-8"))
    from dorofill.models import CharacterPackage

    gold = CharacterPackage.from_json_dict(
        raw, package_dir=str((CHARACTERS / "doro").resolve())
    )
    resolver = ConfigResolver(
        builtin_db=builtin_db,
        user_db=None,
        characters_asset_root=CHARACTERS,
        safe_mode=True,
    )
    snap = resolver.build_snapshot()
    db_pack = snap.get("doro")
    g1 = PromptBuilder.build(gold, user_input="在办公室摸鱼", emotion="开心", action="打滚")
    g2 = PromptBuilder.build(
        db_pack, user_input="在办公室摸鱼", emotion="开心", action="打滚"
    )
    assert g1.positive == g2.positive
    assert g1.negative == g2.negative


def test_user_overrides_ops_and_restore(builtin_db: Path, user_root: Path) -> None:
    runtime = bootstrap_persistence(
        user_data=user_root,
        characters_source=CHARACTERS,
    )
    # Force use of our seeded builtin by copying
    import shutil

    shutil.copy2(builtin_db, runtime.builtin_paths.builtin_db)
    runtime = bootstrap_persistence(
        user_data=user_root,
        characters_source=CHARACTERS,
    )
    with connect(runtime.user_paths.user_db, kind=DatabaseKind.USER) as conn:
        add_override(
            conn,
            target_type="character",
            target_key="doro",
            field_name="prompt.base_prompt",
            op="replace",
            override_value="a custom creature",
            sort_order=0,
        )
        add_override(
            conn,
            target_type="character",
            target_key="doro",
            field_name="prompt.negative_prompt",
            op="append",
            override_value="extra bad tag",
            sort_order=1,
        )
        add_override(
            conn,
            target_type="character",
            target_key="doro",
            field_name="matching.aliases",
            op="prepend",
            override_value=json.dumps(["custom_alias"]),
            sort_order=2,
        )
    resolver = ConfigResolver(
        builtin_db=runtime.builtin_paths.builtin_db,
        user_db=runtime.user_paths.user_db,
        characters_asset_root=CHARACTERS,
    )
    pack = resolver.build_snapshot().get("doro")
    assert pack.prompt.base_prompt == "a custom creature"
    assert "extra bad tag" in pack.prompt.negative_prompt
    assert pack.matching.aliases[0] == "custom_alias"

    with connect(runtime.user_paths.user_db, kind=DatabaseKind.USER) as conn:
        restore_defaults(conn, target_type="character", target_key="doro")
    pack2 = resolver.build_snapshot().get("doro")
    assert pack2.prompt.base_prompt == "a small white quadrupedal chibi creature with a pink hair tuft"


def test_disable_target_and_lora_match(builtin_db: Path, user_root: Path) -> None:
    import shutil

    runtime = bootstrap_persistence(
        user_data=user_root, characters_source=CHARACTERS
    )
    shutil.copy2(builtin_db, runtime.builtin_paths.builtin_db)
    runtime = bootstrap_persistence(
        user_data=user_root, characters_source=CHARACTERS
    )
    snap = runtime.resolver.build_snapshot()
    # hash match
    sha = snap.get("doro").model.lora_sha256
    assert sha
    hit = snap.match_lora(LoraMatchEvidenceV2(sha256=sha, filename="x.safetensors"))
    assert hit.apply_character_config
    assert hit.character_id == "doro"
    # fuzzy low conf
    fuzzy = snap.match_lora(
        LoraMatchEvidenceV2(filename="mydorox_extra.safetensors")
    )
    assert fuzzy.confidence.value == "low"
    assert not fuzzy.apply_character_config
    # unknown
    miss = snap.match_lora(LoraMatchEvidenceV2(filename="totally_unknown_xyz.safetensors"))
    assert not miss.apply_character_config


def test_schema_too_new_refuses_write(user_root: Path) -> None:
    db = user_root / "user.db"
    migrate_user_db(db, backup_dir=user_root / "backups")
    with connect(db, kind=DatabaseKind.USER) as conn:
        set_user_version(conn, 999)
        conn.commit()
    with pytest.raises(SchemaTooNewError):
        migrate_user_db(db, backup_dir=user_root / "backups")


def test_backup_api(user_root: Path) -> None:
    db = user_root / "user.db"
    migrate_user_db(db, backup_dir=user_root / "backups")
    dest = user_root / "backups" / "copy.db"
    backup_database(db, dest)
    assert dest.is_file()
    assert get_user_version(connect(dest, kind=DatabaseKind.USER, writable=False)) >= 1


def test_safe_mode_damaged_db(builtin_db: Path, user_root: Path) -> None:
    import shutil

    bad = user_root / "user.db"
    bad.write_bytes(b"not a sqlite database!!!!")
    runtime = bootstrap_persistence(
        user_data=user_root, characters_source=CHARACTERS
    )
    # ensure builtin available
    shutil.copy2(builtin_db, runtime.builtin_paths.builtin_db)
    runtime = bootstrap_persistence(
        user_data=user_root, characters_source=CHARACTERS
    )
    assert runtime.safe_mode
    assert bad.is_file()  # not deleted
    assert "doro" in runtime.registry or len(runtime.registry) >= 1


def test_registry_facade_no_sql(builtin_db: Path, user_root: Path) -> None:
    runtime = bootstrap_persistence(
        user_data=user_root, characters_source=CHARACTERS
    )
    reg = CharacterRegistry()
    reg.load_from_snapshot(runtime.snapshot)
    assert "doro" in reg
    pack = reg.get("doro")
    built = PromptBuilder.build(pack, user_input="睡觉", emotion="开心")
    assert "drx_doro" in built.positive


def test_resolve_user_data_paths_explicit(tmp_path: Path) -> None:
    paths = resolve_user_data_paths(tmp_path / "u")
    assert paths.user_db.name == "user.db"
    assert paths.cache_db.name == "cache.db"
    paths.ensure_dirs()
    assert paths.backups.is_dir()
    assert paths.thumbnails.is_dir()
    assert not (paths.root / "models").exists()


def test_dev_may_seed_builtin_release_must_not(tmp_path: Path) -> None:
    from dorofill.persistence.bootstrap import (
        BuiltinDatabaseMissingError,
        ensure_builtin_db_available,
    )
    from dorofill.persistence.paths import BuiltinPaths

    missing = tmp_path / "ro" / "builtin.db"
    paths = BuiltinPaths(
        install_root=tmp_path / "ro",
        builtin_db=missing,
        characters_source=CHARACTERS,
        resources_root=tmp_path / "ro",
    )
    with pytest.raises(BuiltinDatabaseMissingError):
        ensure_builtin_db_available(paths, allow_seed=False)
    assert not missing.exists()
    # Dev seed into writable tmp resources
    dev_db = tmp_path / "dev" / "builtin.db"
    dev_paths = BuiltinPaths(
        install_root=tmp_path / "dev",
        builtin_db=dev_db,
        characters_source=CHARACTERS,
        resources_root=tmp_path / "dev",
    )
    ensure_builtin_db_available(dev_paths, allow_seed=True)
    assert dev_db.is_file()
