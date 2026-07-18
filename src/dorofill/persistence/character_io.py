"""Serialize CharacterPackage rows ↔ DTO (no SQL in callers)."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

from dorofill.models import (
    AppearanceLabelZh,
    BackendsConfig,
    CapabilitiesConfig,
    CharacterPackage,
    CloudBackend,
    DefaultsConfig,
    DistributionConfig,
    LocalComfyUIBackend,
    MatchingConfig,
    ModelConfig,
    PresentationLabelZh,
    PresetsConfig,
    PromptConfig,
)
from dorofill.persistence.timeutil import utc_now_iso


def content_hash_for_package(data: dict[str, Any]) -> str:
    payload = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def package_to_json_dict(package: CharacterPackage) -> dict[str, Any]:
    return package.model_dump(mode="json", exclude={"package_dir"})


def upsert_character(
    conn: sqlite3.Connection,
    package: CharacterPackage,
    *,
    source: str,
    package_dir: str | None = None,
    package_dir_hint: str | None = None,
    builtin_version: str | None = None,
) -> None:
    """Insert or replace a full character graph in one transaction caller."""
    now = utc_now_iso()
    data = package_to_json_dict(package)
    digest = content_hash_for_package(data)
    key = package.id

    # Detect builtin vs user column names
    cols = {r[1] for r in conn.execute("PRAGMA table_info(characters)").fetchall()}
    if "package_dir_hint" in cols:
        conn.execute(
            """
            INSERT INTO characters (
              character_key, schema_version, display_name, description, preview,
              source, package_dir_hint, content_hash, is_enabled, builtin_version,
              created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
            ON CONFLICT(character_key) DO UPDATE SET
              schema_version=excluded.schema_version,
              display_name=excluded.display_name,
              description=excluded.description,
              preview=excluded.preview,
              source=excluded.source,
              package_dir_hint=excluded.package_dir_hint,
              content_hash=excluded.content_hash,
              builtin_version=excluded.builtin_version,
              updated_at=excluded.updated_at
            """,
            (
                key,
                package.schema_version,
                package.display_name,
                package.description,
                package.preview,
                source,
                package_dir_hint or package.package_dir,
                digest,
                builtin_version,
                now,
                now,
            ),
        )
    else:
        conn.execute(
            """
            INSERT INTO characters (
              character_key, schema_version, display_name, description, preview,
              source, package_dir, content_hash, is_enabled, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
            ON CONFLICT(character_key) DO UPDATE SET
              schema_version=excluded.schema_version,
              display_name=excluded.display_name,
              description=excluded.description,
              preview=excluded.preview,
              source=excluded.source,
              package_dir=excluded.package_dir,
              content_hash=excluded.content_hash,
              updated_at=excluded.updated_at
            """,
            (
                key,
                package.schema_version,
                package.display_name,
                package.description,
                package.preview,
                source,
                package_dir or package.package_dir,
                digest,
                now,
                now,
            ),
        )

    m = package.model
    conn.execute("DELETE FROM character_model WHERE character_key = ?", (key,))
    conn.execute(
        """
        INSERT INTO character_model (
          character_key, base_model, base_model_revision, lora_path, lora_repo,
          lora_weight_name, lora_size_bytes, lora_sha256, trigger_token, default_weight
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            key,
            m.base_model,
            m.base_model_revision,
            m.lora_path,
            m.lora_repo,
            m.lora_weight_name,
            m.lora_size_bytes,
            m.lora_sha256,
            m.trigger_token,
            m.default_weight,
        ),
    )

    p = package.prompt
    conn.execute("DELETE FROM character_prompt WHERE character_key = ?", (key,))
    conn.execute(
        """
        INSERT INTO character_prompt (
          character_key, template, base_prompt, negative_prompt
        ) VALUES (?, ?, ?, ?)
        """,
        (key, p.template, p.base_prompt, p.negative_prompt or ""),
    )

    conn.execute("DELETE FROM appearance_labels WHERE character_key = ?", (key,))
    for i, lab in enumerate(p.appearance_labels_zh):
        conn.execute(
            """
            INSERT INTO appearance_labels (
              character_key, match_text, label_zh, category, label_kind, sort_order
            ) VALUES (?, ?, ?, NULL, 'appearance', ?)
            """,
            (key, lab.match, lab.label_zh, i),
        )
    for i, lab in enumerate(p.presentation_labels_zh):
        conn.execute(
            """
            INSERT INTO appearance_labels (
              character_key, match_text, label_zh, category, label_kind, sort_order
            ) VALUES (?, ?, ?, ?, 'presentation', ?)
            """,
            (key, lab.match, lab.label_zh, lab.category, i),
        )

    conn.execute("DELETE FROM character_presets WHERE character_key = ?", (key,))
    for i, (k, v) in enumerate(package.presets.emotions.items()):
        conn.execute(
            """
            INSERT INTO character_presets (
              character_key, kind, key_zh, fragment_en, sort_order
            ) VALUES (?, 'emotion', ?, ?, ?)
            """,
            (key, k, v, i),
        )
    for i, (k, v) in enumerate(package.presets.actions.items()):
        conn.execute(
            """
            INSERT INTO character_presets (
              character_key, kind, key_zh, fragment_en, sort_order
            ) VALUES (?, 'action', ?, ?, ?)
            """,
            (key, k, v, i),
        )

    d = package.defaults
    conn.execute("DELETE FROM generation_defaults WHERE character_key = ?", (key,))
    conn.execute(
        """
        INSERT INTO generation_defaults (
          character_key, width, height, steps, guidance_scale, sampler
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        (key, d.width, d.height, d.steps, d.guidance_scale, d.sampler),
    )

    c = package.capabilities
    conn.execute("DELETE FROM character_capabilities WHERE character_key = ?", (key,))
    conn.execute(
        """
        INSERT INTO character_capabilities (
          character_key, text_to_image, image_to_image, image_to_video
        ) VALUES (?, ?, ?, ?)
        """,
        (
            key,
            int(c.text_to_image),
            int(c.image_to_image),
            int(c.image_to_video),
        ),
    )

    local = package.backends.local_comfyui
    cloud = package.backends.cloud
    conn.execute("DELETE FROM character_backends WHERE character_key = ?", (key,))
    conn.execute(
        """
        INSERT INTO character_backends (
          character_key, local_checkpoint_id, local_lora_asset_id, local_workflow,
          cloud_provider, cloud_model, cloud_lora_reference
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            key,
            local.checkpoint_id if local else None,
            local.lora_asset_id if local else None,
            local.workflow if local else None,
            cloud.provider if cloud else None,
            cloud.model if cloud else None,
            cloud.lora_reference if cloud else None,
        ),
    )

    dist = package.distribution
    conn.execute("DELETE FROM character_distribution WHERE character_key = ?", (key,))
    conn.execute(
        """
        INSERT INTO character_distribution (
          character_key, status, license_cleared, remote_asset_url, notice
        ) VALUES (?, ?, ?, ?, ?)
        """,
        (
            key,
            dist.status,
            int(dist.license_cleared),
            dist.remote_asset_url,
            dist.notice or "",
        ),
    )


def upsert_matching_rules(
    conn: sqlite3.Connection,
    package: CharacterPackage,
    *,
    source: str,
    builtin_version: str | None = None,
) -> None:
    """Write lora_profiles + match rules derived from character.matching / model."""
    now = utc_now_iso()
    key = package.id
    profile_key = f"{key}-lora"
    cols = {r[1] for r in conn.execute("PRAGMA table_info(lora_profiles)").fetchall()}

    if "builtin_version" in cols:
        conn.execute(
            """
            INSERT INTO lora_profiles (
              profile_key, character_key, display_name, trigger_token, sha256,
              metadata_id, filename, source, is_enabled, builtin_version,
              created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, NULL, ?, ?, 1, ?, ?, ?)
            ON CONFLICT(profile_key) DO UPDATE SET
              character_key=excluded.character_key,
              display_name=excluded.display_name,
              trigger_token=excluded.trigger_token,
              sha256=excluded.sha256,
              filename=excluded.filename,
              updated_at=excluded.updated_at
            """,
            (
                profile_key,
                key,
                package.display_name,
                package.model.trigger_token,
                package.model.lora_sha256,
                package.model.lora_weight_name or package.model.lora_path,
                source,
                builtin_version,
                now,
                now,
            ),
        )
    else:
        conn.execute(
            """
            INSERT INTO lora_profiles (
              profile_key, character_key, display_name, trigger_token, sha256,
              metadata_id, filename, source, is_enabled, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, NULL, ?, ?, 1, ?, ?)
            ON CONFLICT(profile_key) DO UPDATE SET
              character_key=excluded.character_key,
              display_name=excluded.display_name,
              trigger_token=excluded.trigger_token,
              sha256=excluded.sha256,
              filename=excluded.filename,
              updated_at=excluded.updated_at
            """,
            (
                profile_key,
                key,
                package.display_name,
                package.model.trigger_token,
                package.model.lora_sha256,
                package.model.lora_weight_name or package.model.lora_path,
                source,
                now,
                now,
            ),
        )

    # Replace rules for this character
    conn.execute(
        "DELETE FROM lora_match_rules WHERE character_key = ? OR profile_key = ?",
        (key, profile_key),
    )

    seen_rules: set[str] = set()

    def _add(match_type: str, pattern: str, priority: int) -> None:
        rule_id = f"{source}:{key}:{match_type}:{pattern.casefold()}"
        if rule_id in seen_rules:
            return
        seen_rules.add(rule_id)
        has_bv = "builtin_version" in {
            r[1] for r in conn.execute("PRAGMA table_info(lora_match_rules)").fetchall()
        }
        if has_bv:
            conn.execute(
                """
                INSERT OR REPLACE INTO lora_match_rules (
                  rule_id, profile_key, character_key, match_type, pattern,
                  priority, source, is_enabled, builtin_version, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?)
                """,
                (
                    rule_id,
                    profile_key,
                    key,
                    match_type,
                    pattern,
                    priority,
                    source,
                    builtin_version,
                    now,
                    now,
                ),
            )
        else:
            conn.execute(
                """
                INSERT OR REPLACE INTO lora_match_rules (
                  rule_id, profile_key, character_key, match_type, pattern,
                  priority, source, is_enabled, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?, ?)
                """,
                (
                    rule_id,
                    profile_key,
                    key,
                    match_type,
                    pattern,
                    priority,
                    source,
                    now,
                    now,
                ),
            )

    sha = (package.model.lora_sha256 or "").strip().lower()
    if sha:
        _add("file_hash", sha, 10)
    if package.model.lora_weight_name:
        _add("full_name", Path(package.model.lora_weight_name).name, 30)
    if package.model.lora_path:
        _add("full_name", Path(package.model.lora_path).name, 31)
    for alias in package.matching.aliases:
        _add("alias", alias, 40)
    for token in package.matching.filename_tokens:
        _add("keyword", token, 50)
    for trigger in package.matching.trigger_words or [package.model.trigger_token]:
        if trigger.strip():
            _add("alias", trigger.strip(), 41)
    # fuzzy candidates (low confidence in matcher)
    for token in {*package.matching.filename_tokens, *package.matching.aliases, key}:
        if token.strip():
            _add("fuzzy", token.strip(), 90)


def load_character(
    conn: sqlite3.Connection,
    character_key: str,
    *,
    package_dir: str | None = None,
) -> CharacterPackage | None:
    row = conn.execute(
        "SELECT * FROM characters WHERE character_key = ? AND is_enabled = 1",
        (character_key,),
    ).fetchone()
    if row is None:
        return None
    return _row_to_package(conn, dict(row), package_dir=package_dir)


def list_character_keys(conn: sqlite3.Connection) -> list[str]:
    rows = conn.execute(
        "SELECT character_key FROM characters WHERE is_enabled = 1 ORDER BY character_key"
    ).fetchall()
    return [str(r[0]) for r in rows]


def load_all_characters(
    conn: sqlite3.Connection,
    *,
    resolve_package_dir: Any = None,
) -> dict[str, CharacterPackage]:
    out: dict[str, CharacterPackage] = {}
    for key in list_character_keys(conn):
        pkg_dir = None
        if resolve_package_dir is not None:
            pkg_dir = resolve_package_dir(key)
        pack = load_character(conn, key, package_dir=pkg_dir)
        if pack is not None:
            out[key] = pack
    return out


def _row_to_package(
    conn: sqlite3.Connection,
    char_row: dict[str, Any],
    *,
    package_dir: str | None,
) -> CharacterPackage:
    key = char_row["character_key"]
    m = dict(
        conn.execute(
            "SELECT * FROM character_model WHERE character_key = ?", (key,)
        ).fetchone()
    )
    p = dict(
        conn.execute(
            "SELECT * FROM character_prompt WHERE character_key = ?", (key,)
        ).fetchone()
    )
    d = dict(
        conn.execute(
            "SELECT * FROM generation_defaults WHERE character_key = ?", (key,)
        ).fetchone()
    )
    caps = dict(
        conn.execute(
            "SELECT * FROM character_capabilities WHERE character_key = ?", (key,)
        ).fetchone()
    )
    be = conn.execute(
        "SELECT * FROM character_backends WHERE character_key = ?", (key,)
    ).fetchone()
    be = dict(be) if be else {}
    dist = dict(
        conn.execute(
            "SELECT * FROM character_distribution WHERE character_key = ?", (key,)
        ).fetchone()
    )

    labels = conn.execute(
        """
        SELECT * FROM appearance_labels
        WHERE character_key = ? AND is_enabled = 1
        ORDER BY sort_order, id
        """,
        (key,),
    ).fetchall()
    appearance: list[AppearanceLabelZh] = []
    presentation: list[PresentationLabelZh] = []
    for lab in labels:
        lab = dict(lab)
        if lab["label_kind"] == "appearance":
            appearance.append(
                AppearanceLabelZh(match=lab["match_text"], label_zh=lab["label_zh"])
            )
        else:
            presentation.append(
                PresentationLabelZh(
                    match=lab["match_text"],
                    category=lab["category"] or "character",
                    label_zh=lab["label_zh"],
                )
            )

    presets_rows = conn.execute(
        """
        SELECT * FROM character_presets
        WHERE character_key = ? AND is_enabled = 1
        ORDER BY sort_order, id
        """,
        (key,),
    ).fetchall()
    emotions: dict[str, str] = {}
    actions: dict[str, str] = {}
    for pr in presets_rows:
        pr = dict(pr)
        if pr["kind"] == "emotion":
            emotions[pr["key_zh"]] = pr["fragment_en"]
        else:
            actions[pr["key_zh"]] = pr["fragment_en"]

    local = None
    if be.get("local_checkpoint_id") and be.get("local_lora_asset_id") and be.get(
        "local_workflow"
    ):
        local = LocalComfyUIBackend(
            workflow=be["local_workflow"],
            checkpoint_id=be["local_checkpoint_id"],
            lora_asset_id=be["local_lora_asset_id"],
        )
    cloud = CloudBackend(
        provider=be.get("cloud_provider"),
        model=be.get("cloud_model"),
        lora_reference=be.get("cloud_lora_reference"),
    )

    # Matching from rules
    rules = conn.execute(
        """
        SELECT match_type, pattern FROM lora_match_rules
        WHERE character_key = ? AND is_enabled = 1
        ORDER BY priority, rule_id
        """,
        (key,),
    ).fetchall()
    aliases: list[str] = []
    filename_tokens: list[str] = []
    trigger_words: list[str] = []
    for rule in rules:
        rule = dict(rule)
        mt, pat = str(rule["match_type"]), str(rule["pattern"])
        if mt == "alias":
            if pat not in aliases:
                aliases.append(pat)
            if pat == m["trigger_token"] and pat not in trigger_words:
                trigger_words.append(pat)
        elif mt == "keyword":
            if pat not in filename_tokens:
                filename_tokens.append(pat)

    if m["trigger_token"] and m["trigger_token"] not in trigger_words:
        trigger_words.insert(0, m["trigger_token"])

    data = {
        "schema_version": char_row["schema_version"],
        "id": key,
        "display_name": char_row["display_name"],
        "description": char_row.get("description") or "",
        "preview": char_row.get("preview"),
        "model": {
            "base_model": m["base_model"],
            "base_model_revision": m.get("base_model_revision"),
            "lora_path": m.get("lora_path"),
            "lora_repo": m.get("lora_repo"),
            "lora_weight_name": m.get("lora_weight_name"),
            "lora_size_bytes": m.get("lora_size_bytes"),
            "lora_sha256": m.get("lora_sha256"),
            "trigger_token": m["trigger_token"],
            "default_weight": m["default_weight"],
        },
        "prompt": {
            "template": p["template"],
            "base_prompt": p["base_prompt"],
            "negative_prompt": p.get("negative_prompt") or "",
            "appearance_labels_zh": [a.model_dump() for a in appearance],
            "presentation_labels_zh": [x.model_dump() for x in presentation],
        },
        "presets": {"emotions": emotions, "actions": actions},
        "defaults": {
            "width": d["width"],
            "height": d["height"],
            "steps": d["steps"],
            "guidance_scale": d["guidance_scale"],
            "sampler": d["sampler"],
        },
        "capabilities": {
            "text_to_image": bool(caps["text_to_image"]),
            "image_to_image": bool(caps["image_to_image"]),
            "image_to_video": bool(caps["image_to_video"]),
        },
        "backends": {
            "local_comfyui": local.model_dump() if local else None,
            "cloud": cloud.model_dump(),
        },
        "distribution": {
            "status": dist["status"],
            "license_cleared": bool(dist["license_cleared"]),
            "remote_asset_url": dist.get("remote_asset_url"),
            "notice": dist.get("notice") or "",
        },
        "matching": {
            "aliases": aliases,
            "filename_tokens": filename_tokens,
            "trigger_words": trigger_words,
        },
    }
    resolved_dir = package_dir
    if resolved_dir is None:
        resolved_dir = char_row.get("package_dir") or char_row.get("package_dir_hint")
    return CharacterPackage.from_json_dict(data, package_dir=resolved_dir)
