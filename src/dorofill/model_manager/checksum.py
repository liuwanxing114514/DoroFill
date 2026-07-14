"""SHA-256 与空间检查辅助。"""

from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str) -> bool:
    expected_norm = expected.strip().lower()
    if not expected_norm or expected_norm.startswith("replace_"):
        return False
    return sha256_file(path).lower() == expected_norm
