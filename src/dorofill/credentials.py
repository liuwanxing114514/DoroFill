"""会话级 API Key：仅内存，绝不落盘/写日志。"""

from __future__ import annotations

import threading
from typing import Mapping


class SessionCredentialStore:
    """当前进程会话内的 BYOK Key 存储。

    约束（RUNTIME_AND_MODELS §8 / DECISIONS）：
    - 只存在内存；不写文件、数据库、日志或异常明文。
    - ``__repr__`` / ``__str__`` 不暴露 Key。
    - 提供清除；退出应用时由调用方 ``clear_all``。
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._keys: dict[str, str] = {}

    def set(self, provider: str, key: str | None) -> None:
        provider = provider.strip().lower()
        with self._lock:
            if key is None or not key.strip():
                self._keys.pop(provider, None)
            else:
                self._keys[provider] = key.strip()

    def get(self, provider: str) -> str | None:
        with self._lock:
            return self._keys.get(provider.strip().lower())

    def clear(self, provider: str) -> None:
        with self._lock:
            self._keys.pop(provider.strip().lower(), None)

    def clear_all(self) -> None:
        with self._lock:
            self._keys.clear()

    def has(self, provider: str) -> bool:
        return self.get(provider) is not None

    def providers(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(sorted(self._keys))

    def snapshot_presence(self) -> Mapping[str, bool]:
        """仅暴露「是否已配置」，不含 Key 值。"""
        with self._lock:
            return {name: True for name in self._keys}

    def __repr__(self) -> str:
        with self._lock:
            providers = ", ".join(sorted(self._keys)) or "(empty)"
        return f"SessionCredentialStore(providers=[{providers}])"

    def __str__(self) -> str:
        return repr(self)
