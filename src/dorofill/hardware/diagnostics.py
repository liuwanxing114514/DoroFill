"""Privacy-preserving diagnostic JSON."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

SECRET_KEYS = re.compile(r"(key|token|prompt|image|output|ip|mac|serial|product.?id|username)", re.I)
ABS_PATH = re.compile(r"(?i)(?:[a-z]:\\|/home/|/users/)[^\s\"']+")


def _sanitize(value: Any, key: str = "") -> Any:
    if SECRET_KEYS.search(key):
        return "<redacted>"
    if isinstance(value, dict):
        return {k: _sanitize(v, k) for k, v in value.items() if not SECRET_KEYS.search(k)}
    if isinstance(value, list):
        return [_sanitize(v, key) for v in value]
    if isinstance(value, tuple):
        return [_sanitize(v, key) for v in value]
    if isinstance(value, Path):
        return f"<path>/{value.name}"
    if isinstance(value, str):
        return ABS_PATH.sub("<path>", value)
    return value


def diagnostic_json(report: Any) -> str:
    raw = report.as_dict() if hasattr(report, "as_dict") else report
    safe = _sanitize(raw)
    # Candidates are UI detail, while the public schema requires recommendation.
    safe.pop("candidates", None)
    return json.dumps(safe, ensure_ascii=False, indent=2, sort_keys=True)
