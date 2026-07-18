#!/usr/bin/env python3
"""Verify staged Windows release: builtin.db present, read-only boot, no install writes."""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path, help="Staged DoroFill directory")
    parser.add_argument("--user-data", type=Path, default=None)
    args = parser.parse_args()
    stage = args.stage.resolve()
    builtin = stage / "resources" / "builtin.db"
    exe = stage / "DoroFill.exe"
    report: list[str] = []

    def ok(msg: str) -> None:
        report.append(f"PASS: {msg}")

    def bad(msg: str) -> None:
        report.append(f"FAIL: {msg}")

    if not stage.is_dir():
        bad(f"stage missing: {stage}")
        print("\n".join(report))
        return 1
    if exe.is_file():
        ok(f"EXE present ({exe.stat().st_size} bytes)")
    else:
        bad("DoroFill.exe missing")
    if builtin.is_file():
        ok(f"builtin.db present ({builtin.stat().st_size} bytes)")
        uri = builtin.resolve().as_uri() + "?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            ver = conn.execute("PRAGMA user_version").fetchone()[0]
            n = conn.execute("SELECT COUNT(*) FROM characters").fetchone()[0]
            ok(f"builtin.db opens read-only user_version={ver} characters={n}")
            try:
                conn.execute("CREATE TABLE _write_probe(x INTEGER)")
                bad("builtin.db allowed write (expected read-only)")
            except sqlite3.Error:
                ok("builtin.db rejects writes in mode=ro")
        finally:
            conn.close()
    else:
        bad("resources/builtin.db missing")

    user_data = args.user_data or Path(tempfile.mkdtemp(prefix="dorofill_verify_"))
    user_data.mkdir(parents=True, exist_ok=True)
    # Simulate release boot from stage without writing into stage/resources
    os.environ.setdefault("LOCALAPPDATA", str(user_data.parent))
    from dorofill.persistence.bootstrap import bootstrap_persistence
    from dorofill.persistence.paths import resolve_user_data_paths

    # Use explicit user_data under temp; release=True forbids seeding into stage
    before = builtin.stat().st_mtime if builtin.is_file() else None
    try:
        runtime = bootstrap_persistence(
            user_data=user_data / "DoroFill",
            install_root=stage,
            characters_source=stage / "characters" / "builtin",
            release=True,
            library_root_candidates=[stage / "models"],
        )
        ok(
            f"release bootstrap ok safe_mode={runtime.safe_mode} "
            f"ids={runtime.registry.ids()}"
        )
        assert runtime.user_paths.user_db.is_file()
        ok(f"user.db created under user data: {runtime.user_paths.user_db}")
        assert runtime.user_paths.cache_db.is_file()
        ok("cache.db created")
        if before is not None and builtin.stat().st_mtime == before:
            ok("builtin.db mtime unchanged (no install-dir write)")
        else:
            bad("builtin.db mtime changed during boot")
        pack = runtime.snapshot.get(
            next(i for i in runtime.registry.ids() if i != "__generic__")
        )
        from dorofill.prompt import PromptBuilder

        built = PromptBuilder.build(
            pack, user_input="在办公室摸鱼", emotion="开心", action="打滚"
        )
        ok(f"prompt build ok positive_len={len(built.positive)}")
    except Exception as exc:
        bad(f"release bootstrap failed: {exc}")

    print("\n".join(report))
    return 0 if all(line.startswith("PASS") for line in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
