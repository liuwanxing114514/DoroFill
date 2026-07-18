"""LoRA safetensors 元数据读取（仅解析 header，不依赖 safetensors 包）。"""

from __future__ import annotations

import json
import re
import struct
from pathlib import Path
from typing import Any

_WORD_RE = re.compile(r"[a-zA-Z0-9_\-]+")


def read_safetensors_metadata(path: Path | str) -> dict[str, str]:
    """读取 safetensors ``__metadata__`` 字符串字典；失败返回空 dict。"""
    file_path = Path(path)
    try:
        with file_path.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) < 8:
                return {}
            (header_len,) = struct.unpack("<Q", raw_len)
            if header_len <= 0 or header_len > 100_000_000:
                return {}
            header = json.loads(fh.read(header_len))
    except (OSError, ValueError, json.JSONDecodeError, UnicodeDecodeError):
        return {}
    meta = header.get("__metadata__")
    if not isinstance(meta, dict):
        return {}
    out: dict[str, str] = {}
    for key, value in meta.items():
        if isinstance(key, str) and isinstance(value, str):
            out[key] = value
    return out


def _parse_json_maybe(value: str) -> Any:
    text = (value or "").strip()
    if not text:
        return None
    if text[0] not in "[{":
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def extract_trigger_candidates(metadata: dict[str, str]) -> tuple[str, ...]:
    """从 kohya/modelspec 元数据中提取可能的 trigger / 高频 token。"""
    ordered: list[str] = []
    seen: set[str] = set()

    def _add(token: str) -> None:
        cleaned = (token or "").strip()
        if not cleaned:
            return
        key = cleaned.casefold()
        if key in seen:
            return
        seen.add(key)
        ordered.append(cleaned)

    for key in (
        "ss_tag_frequency",
        "ss_datasets",
        "modelspec.trigger_phrase",
        "modelspec.tags",
    ):
        raw = metadata.get(key)
        if not raw:
            continue
        parsed = _parse_json_maybe(raw)
        if key == "ss_tag_frequency" and isinstance(parsed, dict):
            # {"standard": {"drx_doro": 25, ...}, ...}
            freq: dict[str, int] = {}
            for bucket in parsed.values():
                if not isinstance(bucket, dict):
                    continue
                for tag, count in bucket.items():
                    if not isinstance(tag, str):
                        continue
                    try:
                        n = int(count)
                    except (TypeError, ValueError):
                        n = 0
                    freq[tag] = freq.get(tag, 0) + n
            for tag, _n in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0])):
                # 优先短 token / 下划线触发词，跳过长自然语言 caption
                if " " in tag.strip() and len(tag) > 24:
                    continue
                _add(tag)
        elif key == "ss_datasets" and isinstance(parsed, list):
            for ds in parsed:
                if not isinstance(ds, dict):
                    continue
                tag_frequency = ds.get("tag_frequency")
                if not isinstance(tag_frequency, dict):
                    continue
                for bucket in tag_frequency.values():
                    if not isinstance(bucket, dict):
                        continue
                    for tag in bucket:
                        if isinstance(tag, str) and (" " not in tag or len(tag) <= 24):
                            _add(tag)
        elif isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, str):
                    _add(item)
        elif isinstance(raw, str) and key.startswith("modelspec"):
            for part in re.split(r"[,|]", raw):
                _add(part)

    # 标题/输出名也可能含角色 stem（仅作候选，匹配器再做精确规则）
    for key in ("ss_output_name", "modelspec.title"):
        raw = metadata.get(key) or ""
        for word in _WORD_RE.findall(raw):
            if len(word) >= 3:
                _add(word)

    return tuple(ordered)


def load_lora_trigger_candidates(path: Path | str | None) -> tuple[str, ...]:
    if path is None:
        return ()
    file_path = Path(path)
    if not file_path.is_file():
        return ()
    return extract_trigger_candidates(read_safetensors_metadata(file_path))
