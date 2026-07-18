"""builtin.db schema v1 (official read-only content)."""

from __future__ import annotations

BUILTIN_SCHEMA_VERSION = 1

BUILTIN_V1_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
  version INTEGER PRIMARY KEY,
  applied_at TEXT NOT NULL,
  app_version TEXT
);

CREATE TABLE IF NOT EXISTS builtin_content_meta (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  content_version TEXT NOT NULL,
  built_at TEXT NOT NULL,
  min_app_version TEXT
);

CREATE TABLE IF NOT EXISTS characters (
  character_key TEXT PRIMARY KEY,
  schema_version INTEGER NOT NULL,
  display_name TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  preview TEXT,
  source TEXT NOT NULL DEFAULT 'builtin' CHECK (source = 'builtin'),
  package_dir_hint TEXT,
  content_hash TEXT,
  is_enabled INTEGER NOT NULL DEFAULT 1,
  builtin_version TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS character_model (
  character_key TEXT PRIMARY KEY REFERENCES characters(character_key) ON DELETE CASCADE,
  base_model TEXT NOT NULL,
  base_model_revision TEXT,
  lora_path TEXT,
  lora_repo TEXT,
  lora_weight_name TEXT,
  lora_size_bytes INTEGER,
  lora_sha256 TEXT,
  trigger_token TEXT NOT NULL,
  default_weight REAL NOT NULL DEFAULT 1.0
);

CREATE TABLE IF NOT EXISTS character_prompt (
  character_key TEXT PRIMARY KEY REFERENCES characters(character_key) ON DELETE CASCADE,
  template TEXT NOT NULL,
  base_prompt TEXT NOT NULL,
  negative_prompt TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS appearance_labels (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  character_key TEXT NOT NULL REFERENCES characters(character_key) ON DELETE CASCADE,
  match_text TEXT NOT NULL,
  label_zh TEXT NOT NULL,
  category TEXT,
  label_kind TEXT NOT NULL CHECK (label_kind IN ('appearance', 'presentation')),
  sort_order INTEGER NOT NULL DEFAULT 0,
  is_enabled INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS character_presets (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  character_key TEXT NOT NULL REFERENCES characters(character_key) ON DELETE CASCADE,
  kind TEXT NOT NULL CHECK (kind IN ('emotion', 'action')),
  key_zh TEXT NOT NULL,
  fragment_en TEXT NOT NULL DEFAULT '',
  sort_order INTEGER NOT NULL DEFAULT 0,
  is_enabled INTEGER NOT NULL DEFAULT 1,
  UNIQUE (character_key, kind, key_zh)
);

CREATE TABLE IF NOT EXISTS generation_defaults (
  character_key TEXT PRIMARY KEY REFERENCES characters(character_key) ON DELETE CASCADE,
  width INTEGER NOT NULL,
  height INTEGER NOT NULL,
  steps INTEGER NOT NULL,
  guidance_scale REAL NOT NULL,
  sampler TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS character_capabilities (
  character_key TEXT PRIMARY KEY REFERENCES characters(character_key) ON DELETE CASCADE,
  text_to_image INTEGER NOT NULL DEFAULT 1,
  image_to_image INTEGER NOT NULL DEFAULT 0,
  image_to_video INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS character_backends (
  character_key TEXT PRIMARY KEY REFERENCES characters(character_key) ON DELETE CASCADE,
  local_checkpoint_id TEXT,
  local_lora_asset_id TEXT,
  local_workflow TEXT,
  cloud_provider TEXT,
  cloud_model TEXT,
  cloud_lora_reference TEXT
);

CREATE TABLE IF NOT EXISTS character_distribution (
  character_key TEXT PRIMARY KEY REFERENCES characters(character_key) ON DELETE CASCADE,
  status TEXT NOT NULL,
  license_cleared INTEGER NOT NULL DEFAULT 0,
  remote_asset_url TEXT,
  notice TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS lora_profiles (
  profile_key TEXT PRIMARY KEY,
  character_key TEXT,
  display_name TEXT NOT NULL,
  trigger_token TEXT,
  sha256 TEXT,
  metadata_id TEXT,
  filename TEXT,
  source TEXT NOT NULL DEFAULT 'builtin' CHECK (source = 'builtin'),
  is_enabled INTEGER NOT NULL DEFAULT 1,
  builtin_version TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lora_match_rules (
  rule_id TEXT PRIMARY KEY,
  profile_key TEXT,
  character_key TEXT,
  match_type TEXT NOT NULL CHECK (
    match_type IN (
      'file_hash', 'metadata_id', 'full_name', 'alias', 'keyword', 'fuzzy', 'manual_bind'
    )
  ),
  pattern TEXT NOT NULL,
  priority INTEGER NOT NULL DEFAULT 100,
  source TEXT NOT NULL DEFAULT 'builtin' CHECK (source = 'builtin'),
  is_enabled INTEGER NOT NULL DEFAULT 1,
  builtin_version TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
"""
