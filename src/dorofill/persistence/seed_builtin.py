"""Build resources/builtin.db from official character.json sources."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from dorofill.models import CharacterPackage
from dorofill.persistence.character_io import upsert_character, upsert_matching_rules
from dorofill.persistence.schema import init_builtin_db
from dorofill.persistence.timeutil import utc_now_iso

LOGGER = logging.getLogger(__name__)


def seed_builtin_db(
    dest: Path,
    *,
    characters_root: Path,
    content_version: str | None = None,
) -> list[str]:
    """Create builtin.db from characters_root/*/character.json. Idempotent rebuild."""
    dest = Path(dest)
    root = Path(characters_root)
    conn = init_builtin_db(dest)
    seeded: list[str] = []
    version = content_version or utc_now_iso()
    try:
        conn.execute(
            """
            INSERT INTO builtin_content_meta (id, content_version, built_at, min_app_version)
            VALUES (1, ?, ?, ?)
            """,
            (version, utc_now_iso(), "0.6.5"),
        )
        if not root.is_dir():
            raise FileNotFoundError(f"characters root missing: {root}")

        children = sorted(
            (p for p in root.iterdir() if p.is_dir()),
            key=lambda p: p.name.lower(),
        )
        for child in children:
            config = child / "character.json"
            if not config.is_file():
                continue
            data = json.loads(config.read_text(encoding="utf-8"))
            package = CharacterPackage.from_json_dict(
                data, package_dir=str(child.resolve())
            )
            upsert_character(
                conn,
                package,
                source="builtin",
                package_dir_hint=str(child.resolve()),
                builtin_version=version,
            )
            upsert_matching_rules(
                conn,
                package,
                source="builtin",
                builtin_version=version,
            )
            seeded.append(package.id)
            LOGGER.info("seeded builtin character %s", package.id)
        conn.commit()
    finally:
        conn.close()
    if not seeded:
        raise RuntimeError(f"no characters seeded from {root}")
    return seeded
