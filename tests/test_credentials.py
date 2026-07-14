"""BYOK 凭证：仅会话内存，不落盘。"""

from __future__ import annotations

from pathlib import Path

from dorofill.credentials import SessionCredentialStore


def test_key_stays_in_memory_only(tmp_path: Path) -> None:
    store = SessionCredentialStore()
    secret = "hf_test_secret_do_not_log"
    store.set("huggingface", secret)
    assert store.get("huggingface") == secret
    assert store.has("huggingface")

    # 工作区内不应出现 Key 明文文件
    for path in tmp_path.rglob("*"):
        if path.is_file():
            text = path.read_text(encoding="utf-8", errors="ignore")
            assert secret not in text

    # repr/str 不泄露
    assert secret not in repr(store)
    assert secret not in str(store)

    store.clear("huggingface")
    assert store.get("huggingface") is None


def test_clear_all() -> None:
    store = SessionCredentialStore()
    store.set("huggingface", "abc")
    store.clear_all()
    assert store.providers() == ()
