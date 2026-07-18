"""User override application (whitelist + explicit sort_order)."""

from __future__ import annotations

import copy
import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from dorofill.models import CharacterPackage
from dorofill.persistence.timeutil import utc_now_iso
from dorofill.prompt_rules import merge_prompt_tags

# Whitelisted field paths for character overrides
ALLOWED_CHARACTER_FIELDS = frozenset(
    {
        "display_name",
        "prompt.template",
        "prompt.base_prompt",
        "prompt.negative_prompt",
        "model.trigger_token",
        "model.default_weight",
        "model.lora_path",
        "defaults.width",
        "defaults.height",
        "defaults.steps",
        "defaults.guidance_scale",
        "defaults.sampler",
        "presets.emotions",
        "presets.actions",
        "matching.aliases",
        "matching.filename_tokens",
        "matching.trigger_words",
        "prompt.appearance_labels_zh",
        "prompt.presentation_labels_zh",
    }
)

ALLOWED_OPS = frozenset(
    {"replace", "append", "prepend", "remove", "disable_target"}
)


@dataclass(frozen=True, slots=True)
class OverrideRow:
    id: int
    target_type: str
    target_key: str
    field_name: str
    op: str
    override_value: str
    sort_order: int
    is_enabled: bool


class OverrideError(ValueError):
    pass


def _split_tags(text: str) -> list[str]:
    return [p.strip() for p in (text or "").split(",") if p.strip()]


def _join_tags(parts: list[str]) -> str:
    return merge_prompt_tags(parts)


def _parse_value(raw: str) -> Any:
    text = (raw or "").strip()
    if not text:
        return ""
    if text[0] in "[{":
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return text
    return text


def _get_path(data: dict[str, Any], path: str) -> Any:
    cur: Any = data
    for part in path.split("."):
        if not isinstance(cur, dict):
            return None
        cur = cur.get(part)
    return cur


def _set_path(data: dict[str, Any], path: str, value: Any) -> None:
    parts = path.split(".")
    cur: Any = data
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def apply_overrides_to_dict(
    data: dict[str, Any],
    overrides: list[OverrideRow],
) -> dict[str, Any]:
    """Apply enabled overrides in (sort_order, id) order."""
    out = copy.deepcopy(data)
    ordered = sorted(
        (o for o in overrides if o.is_enabled),
        key=lambda o: (o.sort_order, o.id),
    )
    for ov in ordered:
        if ov.op not in ALLOWED_OPS:
            raise OverrideError(f"unsupported op: {ov.op}")
        if ov.target_type == "character" and ov.field_name not in ALLOWED_CHARACTER_FIELDS:
            if ov.op != "disable_target":
                raise OverrideError(f"field not whitelisted: {ov.field_name}")

        if ov.op == "disable_target":
            # Marker consumed by resolver (entity-level)
            out.setdefault("_disabled_targets", [])
            out["_disabled_targets"].append(ov.target_key)
            continue

        field = ov.field_name
        value = _parse_value(ov.override_value)
        current = _get_path(out, field)

        if ov.op == "replace":
            _set_path(out, field, value)
        elif ov.op == "append":
            if isinstance(current, list):
                items = value if isinstance(value, list) else [value]
                _set_path(out, field, list(current) + items)
            elif isinstance(current, dict) and isinstance(value, dict):
                merged = dict(current)
                merged.update(value)
                _set_path(out, field, merged)
            else:
                base = _split_tags(str(current or ""))
                add = value if isinstance(value, list) else _split_tags(str(value))
                _set_path(out, field, _join_tags(base + add))
        elif ov.op == "prepend":
            if isinstance(current, list):
                items = value if isinstance(value, list) else [value]
                _set_path(out, field, items + list(current))
            elif isinstance(current, dict) and isinstance(value, dict):
                merged = dict(value)
                merged.update(current)
                _set_path(out, field, merged)
            else:
                base = _split_tags(str(current or ""))
                add = value if isinstance(value, list) else _split_tags(str(value))
                _set_path(out, field, _join_tags(add + base))
        elif ov.op == "remove":
            if isinstance(current, list):
                remove_set = {
                    json.dumps(v, sort_keys=True) if isinstance(v, dict) else str(v)
                    for v in (value if isinstance(value, list) else [value])
                }
                kept = [
                    x
                    for x in current
                    if (
                        json.dumps(x, sort_keys=True)
                        if isinstance(x, dict)
                        else str(x)
                    )
                    not in remove_set
                ]
                _set_path(out, field, kept)
            elif isinstance(current, dict) and isinstance(value, (str, list)):
                keys = value if isinstance(value, list) else [value]
                merged = {k: v for k, v in current.items() if k not in keys}
                _set_path(out, field, merged)
            else:
                base = _split_tags(str(current or ""))
                remove = {
                    str(x).strip().casefold()
                    for x in (value if isinstance(value, list) else _split_tags(str(value)))
                }
                kept = [t for t in base if t.casefold() not in remove]
                _set_path(out, field, _join_tags(kept))
    out.pop("_disabled_targets", None)
    return out


def load_overrides(
    conn: sqlite3.Connection,
    *,
    target_type: str,
    target_key: str,
) -> list[OverrideRow]:
    rows = conn.execute(
        """
        SELECT id, target_type, target_key, field_name, op, override_value,
               sort_order, is_enabled
        FROM user_overrides
        WHERE target_type = ? AND target_key = ?
        ORDER BY sort_order ASC, id ASC
        """,
        (target_type, target_key),
    ).fetchall()
    return [
        OverrideRow(
            id=int(r["id"]),
            target_type=str(r["target_type"]),
            target_key=str(r["target_key"]),
            field_name=str(r["field_name"]),
            op=str(r["op"]),
            override_value=str(r["override_value"] or ""),
            sort_order=int(r["sort_order"]),
            is_enabled=bool(r["is_enabled"]),
        )
        for r in rows
    ]


def add_override(
    conn: sqlite3.Connection,
    *,
    target_type: str,
    target_key: str,
    field_name: str,
    op: str,
    override_value: str = "",
    sort_order: int = 0,
) -> int:
    if op not in ALLOWED_OPS:
        raise OverrideError(f"unsupported op: {op}")
    if (
        target_type == "character"
        and op != "disable_target"
        and field_name not in ALLOWED_CHARACTER_FIELDS
    ):
        raise OverrideError(f"field not whitelisted: {field_name}")
    now = utc_now_iso()
    cur = conn.execute(
        """
        INSERT INTO user_overrides (
          target_type, target_key, field_name, op, override_value,
          sort_order, is_enabled, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?)
        """,
        (
            target_type,
            target_key,
            field_name,
            op,
            override_value,
            sort_order,
            now,
            now,
        ),
    )
    return int(cur.lastrowid)


def restore_defaults(
    conn: sqlite3.Connection,
    *,
    target_type: str,
    target_key: str,
    field_name: str | None = None,
) -> int:
    """Delete override rows; does not touch builtin.db."""
    if field_name is None:
        cur = conn.execute(
            "DELETE FROM user_overrides WHERE target_type = ? AND target_key = ?",
            (target_type, target_key),
        )
    else:
        cur = conn.execute(
            """
            DELETE FROM user_overrides
            WHERE target_type = ? AND target_key = ? AND field_name = ?
            """,
            (target_type, target_key, field_name),
        )
    return int(cur.rowcount)


def apply_character_overrides(
    package: CharacterPackage,
    overrides: list[OverrideRow],
) -> CharacterPackage:
    data = package.model_dump(mode="json", exclude={"package_dir"})
    merged = apply_overrides_to_dict(data, overrides)
    return CharacterPackage.from_json_dict(merged, package_dir=package.package_dir)
