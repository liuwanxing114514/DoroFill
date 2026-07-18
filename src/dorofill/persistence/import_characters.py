"""Import character.json trees into user.db (idempotent by content_hash)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from dorofill.models import CharacterPackage
from dorofill.persistence.character_io import (
    content_hash_for_package,
    package_to_json_dict,
    upsert_character,
    upsert_matching_rules,
)
from dorofill.persistence.connection import DatabaseKind, connection

LOGGER = logging.getLogger(__name__)


def import_character_dir_to_user_db(
    user_db: Path,
    root: Path,
    *,
    skip_keys: set[str] | None = None,
) -> int:
    skip = skip_keys or set()
    root = Path(root)
    if not root.is_dir():
        return 0
    imported = 0
    with connection(user_db, kind=DatabaseKind.USER, writable=True) as conn:
        for child in sorted(root.iterdir(), key=lambda p: p.name.lower()):
            if not child.is_dir():
                continue
            config = child / "character.json"
            if not config.is_file():
                continue
            try:
                data = json.loads(config.read_text(encoding="utf-8"))
                package = CharacterPackage.from_json_dict(
                    data, package_dir=str(child.resolve())
                )
            except Exception as exc:
                LOGGER.warning("skip import %s: %s", child, exc)
                continue
            if package.id in skip:
                continue
            digest = content_hash_for_package(package_to_json_dict(package))
            row = conn.execute(
                "SELECT content_hash FROM characters WHERE character_key = ?",
                (package.id,),
            ).fetchone()
            if row and row["content_hash"] == digest:
                continue
            upsert_character(
                conn,
                package,
                source="imported",
                package_dir=str(child.resolve()),
            )
            upsert_matching_rules(conn, package, source="imported")
            imported += 1
    return imported
