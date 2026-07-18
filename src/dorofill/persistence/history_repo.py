"""generation_history in user.db."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from dorofill.persistence.connection import DatabaseKind, connection
from dorofill.persistence.timeutil import utc_now_iso


def record_generation(
    user_db: Path,
    *,
    character_key: str | None,
    seed: int | None,
    positive: str,
    negative: str,
    params: dict[str, Any] | None = None,
    output_path_rel: str | None = None,
    fingerprint: str | None = None,
    session_id: str | None = None,
) -> str:
    run_id = uuid.uuid4().hex
    with connection(user_db, kind=DatabaseKind.USER, writable=True) as conn:
        conn.execute(
            """
            INSERT INTO generation_history (
              run_id, session_id, character_key, lora_profile_key, seed,
              positive, negative, params_json, fingerprint,
              output_path_rel, thumb_path_rel, created_at
            ) VALUES (?, ?, ?, NULL, ?, ?, ?, ?, ?, ?, NULL, ?)
            """,
            (
                run_id,
                session_id,
                character_key,
                seed,
                positive or "",
                negative or "",
                json.dumps(params or {}, ensure_ascii=False),
                fingerprint,
                output_path_rel,
                utc_now_iso(),
            ),
        )
    return run_id


def list_recent(
    user_db: Path, *, limit: int = 8
) -> list[dict[str, Any]]:
    with connection(user_db, kind=DatabaseKind.USER, writable=False) as conn:
        rows = conn.execute(
            """
            SELECT * FROM generation_history
            ORDER BY created_at DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]
