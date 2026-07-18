#!/usr/bin/env python3
"""Build resources/builtin.db from characters/ for packaging and runtime."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dorofill.persistence.seed_builtin import seed_builtin_db  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--characters",
        type=Path,
        default=ROOT / "characters",
        help="Source characters directory",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "resources" / "builtin.db",
        help="Output builtin.db path",
    )
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    seeded = seed_builtin_db(args.out, characters_root=args.characters)
    print(f"wrote {args.out} characters={','.join(seeded)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
