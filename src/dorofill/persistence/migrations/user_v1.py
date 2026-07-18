"""user.db schema v1."""

from __future__ import annotations

USER_SCHEMA_VERSION = 1

USER_V1_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
  version INTEGER PRIMARY KEY,
  applied_at TEXT NOT NULL,
  app_version TEXT
);

CREATE TABLE IF NOT EXISTS library_roots (
  root_id TEXT PRIMARY KEY,
  label TEXT NOT NULL,
  root_path_abs TEXT NOT NULL,
  is_default INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS characters (
  character_key TEXT PRIMARY KEY,
  schema_version INTEGER NOT NULL,
  display_name TEXT NOT NULL,
  description TEXT NOT NULL DEFAULT '',
  preview TEXT,
  source TEXT NOT NULL CHECK (source IN ('user', 'imported')),
  package_dir TEXT,
  content_hash TEXT,
  is_enabled INTEGER NOT NULL DEFAULT 1,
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
  root_id TEXT REFERENCES library_roots(root_id),
  path_rel TEXT,
  path_abs_last TEXT,
  filename TEXT,
  source TEXT NOT NULL CHECK (source IN ('user', 'imported')),
  is_enabled INTEGER NOT NULL DEFAULT 1,
  is_missing INTEGER NOT NULL DEFAULT 0,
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
  source TEXT NOT NULL CHECK (source IN ('user', 'imported')),
  is_enabled INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_overrides (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  target_type TEXT NOT NULL,
  target_key TEXT NOT NULL,
  field_name TEXT NOT NULL,
  op TEXT NOT NULL CHECK (
    op IN ('replace', 'append', 'prepend', 'remove', 'disable_target')
  ),
  override_value TEXT NOT NULL DEFAULT '',
  sort_order INTEGER NOT NULL DEFAULT 0,
  is_enabled INTEGER NOT NULL DEFAULT 1,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_user_overrides_target
  ON user_overrides (target_type, target_key, field_name, sort_order, id);

CREATE TABLE IF NOT EXISTS generation_presets (
  preset_id TEXT PRIMARY KEY,
  name TEXT NOT NULL,
  character_key TEXT,
  width INTEGER,
  height INTEGER,
  steps INTEGER,
  guidance_scale REAL,
  sampler TEXT,
  lora_weight REAL,
  aspect TEXT,
  created_at TEXT NOT NULL,
  updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS favorites (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  item_type TEXT NOT NULL,
  item_key TEXT NOT NULL,
  rank INTEGER NOT NULL DEFAULT 0,
  created_at TEXT NOT NULL,
  UNIQUE (item_type, item_key)
);

CREATE TABLE IF NOT EXISTS recent_items (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  item_type TEXT NOT NULL,
  item_key TEXT NOT NULL,
  touched_at TEXT NOT NULL,
  UNIQUE (item_type, item_key)
);

CREATE TABLE IF NOT EXISTS generation_history (
  run_id TEXT PRIMARY KEY,
  session_id TEXT,
  character_key TEXT,
  lora_profile_key TEXT,
  seed INTEGER,
  positive TEXT NOT NULL DEFAULT '',
  negative TEXT NOT NULL DEFAULT '',
  params_json TEXT NOT NULL DEFAULT '{}',
  fingerprint TEXT,
  output_path_rel TEXT,
  thumb_path_rel TEXT,
  created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_generation_history_created
  ON generation_history (created_at DESC);

CREATE TABLE IF NOT EXISTS app_settings (
  key TEXT PRIMARY KEY,
  value_json TEXT NOT NULL,
  updated_at TEXT NOT NULL
);
"""
