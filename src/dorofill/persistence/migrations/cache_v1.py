"""cache.db schema v1 (rebuildable)."""

from __future__ import annotations

CACHE_SCHEMA_VERSION = 1

CACHE_V1_SQL = """
CREATE TABLE IF NOT EXISTS schema_migrations (
  version INTEGER PRIMARY KEY,
  applied_at TEXT NOT NULL,
  app_version TEXT
);

CREATE TABLE IF NOT EXISTS scan_entries (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  root_id TEXT,
  path_rel TEXT NOT NULL,
  path_abs TEXT,
  sha256 TEXT,
  size_bytes INTEGER,
  mtime_ns INTEGER,
  kind TEXT NOT NULL,
  scanned_at TEXT NOT NULL,
  UNIQUE (root_id, path_rel)
);

CREATE TABLE IF NOT EXISTS thumb_index (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  source_path_rel TEXT NOT NULL UNIQUE,
  thumb_path_rel TEXT NOT NULL,
  width INTEGER,
  height INTEGER,
  created_at TEXT NOT NULL
);
"""
