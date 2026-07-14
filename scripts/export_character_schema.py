"""从 CharacterPackage 导出 schemas/character.schema.json。"""

from __future__ import annotations

import json
from pathlib import Path

from dorofill.models import CharacterPackage

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SCHEMA_PATH = _REPO_ROOT / "schemas" / "character.schema.json"


def main() -> None:
    _SCHEMA_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        CharacterPackage.json_schema(),
        indent=2,
        ensure_ascii=False,
    )
    _SCHEMA_PATH.write_text(payload + "\n", encoding="utf-8")
    print(f"wrote {_SCHEMA_PATH}")


if __name__ == "__main__":
    main()
