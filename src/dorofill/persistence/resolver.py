"""ConfigResolver: merge builtin + user + overrides into CharacterPackage DTOs."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

from dorofill.generic_character import build_generic_character_package
from dorofill.models import CharacterPackage
from dorofill.persistence.character_io import load_all_characters, load_character
from dorofill.persistence.connection import DatabaseKind, connection
from dorofill.persistence.match import (
    LoraMatchEvidenceV2,
    MatchRule,
    load_match_rules,
    match_with_rules,
    merge_rule_lists,
    resolve_prompt_character,
)
from dorofill.persistence.overrides import (
    apply_character_overrides,
    load_overrides,
    restore_defaults,
)
from dorofill.character_match import CharacterMatchResult

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class ResolvedConfigSnapshot:
    """Frozen config set for Preview → Generate (no further DB reads)."""

    characters: dict[str, CharacterPackage]
    match_rules: tuple[MatchRule, ...]
    generic: CharacterPackage
    safe_mode: bool = False

    def get(self, character_id: str) -> CharacterPackage:
        if character_id == self.generic.id:
            return self.generic
        pack = self.characters.get(character_id)
        if pack is None:
            known = ", ".join(sorted(self.characters)) or "(none)"
            raise KeyError(
                f"unknown character_id={character_id!r}; registered: {known}"
            )
        return pack

    def list_characters(self) -> list[CharacterPackage]:
        return [self.characters[k] for k in sorted(self.characters)]

    def ids(self) -> list[str]:
        return sorted(self.characters)

    def match_lora(self, evidence: LoraMatchEvidenceV2) -> CharacterMatchResult:
        return match_with_rules(
            self.list_characters(), evidence, self.match_rules
        )

    def resolve_for_match(self, result: CharacterMatchResult) -> CharacterPackage:
        return resolve_prompt_character(result, self.list_characters())


@dataclass(slots=True)
class ConfigResolver:
    """Loads and merges configuration; never used by PromptBuilder directly for SQL."""

    builtin_db: Path
    user_db: Path | None
    characters_asset_root: Path
    safe_mode: bool = False
    _disabled_character_keys: set[str] = field(default_factory=set)

    def resolve_package_dir(self, character_key: str) -> str | None:
        # Prefer on-disk package dirs for LoRA file resolution
        for base in (
            self.characters_asset_root / character_key,
            self.characters_asset_root.parent / "builtin" / character_key
            if self.characters_asset_root.name != "builtin"
            else self.characters_asset_root / character_key,
        ):
            if (base / "character.json").is_file() or base.is_dir():
                # package dir even without json (assets only)
                if base.is_dir():
                    return str(base.resolve())
        # repo layout characters/<id>
        candidate = self.characters_asset_root / character_key
        if candidate.is_dir():
            return str(candidate.resolve())
        return None

    def build_snapshot(self) -> ResolvedConfigSnapshot:
        builtin_chars: dict[str, CharacterPackage] = {}
        builtin_rules: list[MatchRule] = []
        try:
            with connection(self.builtin_db, kind=DatabaseKind.BUILTIN) as conn:
                builtin_chars = load_all_characters(
                    conn, resolve_package_dir=self.resolve_package_dir
                )
                builtin_rules = load_match_rules(conn)
        except Exception as exc:
            LOGGER.error("builtin.db load failed: %s", exc)
            raise

        user_chars: dict[str, CharacterPackage] = {}
        user_rules: list[MatchRule] = []
        disabled: set[str] = set()

        if self.user_db is not None and not self.safe_mode:
            try:
                with connection(
                    self.user_db, kind=DatabaseKind.USER, writable=False
                ) as conn:
                    user_chars = load_all_characters(
                        conn, resolve_package_dir=self.resolve_package_dir
                    )
                    user_rules = load_match_rules(conn)
                    # disable_target overrides
                    rows = conn.execute(
                        """
                        SELECT target_key FROM user_overrides
                        WHERE target_type = 'character' AND op = 'disable_target'
                          AND is_enabled = 1
                        """
                    ).fetchall()
                    disabled = {str(r[0]) for r in rows}
            except Exception as exc:
                LOGGER.warning("user.db read failed in resolver: %s", exc)

        # Merge priority for character ownership:
        # user/imported character rows win for their keys UNLESS builtin key exists
        # and we treat builtin as system specialty — per product:
        # user exclusive > system exclusive for *same* key: builtin wins for
        # official ids (cannot shadow), user-only keys added.
        merged: dict[str, CharacterPackage] = dict(builtin_chars)
        for key, pack in user_chars.items():
            if key in builtin_chars:
                # User cannot replace builtin package wholesale; overlays apply below
                continue
            merged[key] = pack

        # Apply per-character field overrides from user.db onto final packages
        if self.user_db is not None and not self.safe_mode:
            try:
                with connection(
                    self.user_db, kind=DatabaseKind.USER, writable=False
                ) as conn:
                    for key in list(merged.keys()):
                        if key in disabled:
                            del merged[key]
                            continue
                        ovs = load_overrides(
                            conn, target_type="character", target_key=key
                        )
                        field_ovs = [o for o in ovs if o.op != "disable_target"]
                        if field_ovs:
                            merged[key] = apply_character_overrides(
                                merged[key], field_ovs
                            )
            except Exception as exc:
                LOGGER.warning("override apply failed: %s", exc)

        rules = merge_rule_lists(user_rules, builtin_rules)
        # Drop rules pointing at disabled characters
        rules = [r for r in rules if r.character_key not in disabled]

        return ResolvedConfigSnapshot(
            characters=merged,
            match_rules=tuple(rules),
            generic=build_generic_character_package(),
            safe_mode=self.safe_mode,
        )

    def restore_character_defaults(
        self, character_key: str, *, field_name: str | None = None
    ) -> int:
        if self.safe_mode or self.user_db is None:
            raise RuntimeError("cannot restore defaults in safe mode")
        with connection(self.user_db, kind=DatabaseKind.USER, writable=True) as conn:
            return restore_defaults(
                conn,
                target_type="character",
                target_key=character_key,
                field_name=field_name,
            )

    def load_raw_builtin(self, character_key: str) -> CharacterPackage | None:
        with connection(self.builtin_db, kind=DatabaseKind.BUILTIN) as conn:
            return load_character(
                conn,
                character_key,
                package_dir=self.resolve_package_dir(character_key),
            )
