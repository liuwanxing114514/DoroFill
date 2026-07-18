"""Prompt 相关轻量类型（无业务依赖，供 normalize / PromptBuilder / presentation 共享）。"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class NormalizedHit:
    """自由输入中一次短语命中及其实际发出的英文 tags。"""

    phrase_zh: str
    en_tags: tuple[str, ...] = ()
