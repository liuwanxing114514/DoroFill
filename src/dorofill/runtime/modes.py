"""运行模式枚举。"""

from __future__ import annotations

from enum import Enum


class RuntimeMode(str, Enum):
    """与 UI「生成方式」一致。"""

    AUTO = "auto"
    LOCAL = "local"
    CLOUD = "cloud"

    @classmethod
    def from_label(cls, label: str) -> RuntimeMode:
        mapping = {
            "自动选择（推荐）": cls.AUTO,
            "自动选择": cls.AUTO,
            "本地生成": cls.LOCAL,
            "云 API": cls.CLOUD,
            "auto": cls.AUTO,
            "local": cls.LOCAL,
            "cloud": cls.CLOUD,
        }
        key = label.strip()
        if key not in mapping:
            raise ValueError(f"unknown runtime mode label: {label}")
        return mapping[key]

    def ui_label(self) -> str:
        return {
            RuntimeMode.AUTO: "自动选择（推荐）",
            RuntimeMode.LOCAL: "本地生成",
            RuntimeMode.CLOUD: "云 API",
        }[self]
