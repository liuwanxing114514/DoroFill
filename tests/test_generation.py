"""GenerationService：mock 路径、双角色同一流程、单并发。"""

from __future__ import annotations

import threading
from pathlib import Path

from dorofill.comfyui.client import ComfyUIClient
from dorofill.generation import GenerateRequest, GenerationService
from dorofill.registry import CharacterRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
CHARACTERS_ROOT = REPO_ROOT / "characters"


def _service(**kwargs: object) -> GenerationService:
    registry = CharacterRegistry()
    registry.load(CHARACTERS_ROOT)
    # 不可达地址 + 短超时，避免探测挂起
    client = ComfyUIClient(base_url="http://127.0.0.1:9", timeout_sec=0.3)
    return GenerationService(
        registry,
        client,
        workflow_root=REPO_ROOT,
        **kwargs,  # type: ignore[arg-type]
    )


def test_mock_force_generates_for_both_characters() -> None:
    service = _service(mock_force=True)
    for cid in ("doro", "demo_pup"):
        result = service.generate(
            GenerateRequest(
                character_id=cid,
                user_input="加班",
                emotion=None,
                action=None,
                seed=7,
                aspect_ratio="1:1",
            )
        )
        assert result.ok
        assert result.backend == "mock"
        assert result.image is not None
        assert result.image.size == (1024, 1024)
        assert result.prompt.character_id == cid
        assert "working overtime" in result.prompt.positive


def test_mock_fallback_when_unhealthy() -> None:
    service = _service(mock=True, mock_force=False)
    result = service.generate(
        GenerateRequest(character_id="doro", user_input="sleeping", seed=1)
    )
    assert result.ok
    assert result.backend == "mock"


def test_without_mock_returns_error_when_unhealthy() -> None:
    service = _service(mock=False, mock_force=False)
    result = service.generate(
        GenerateRequest(character_id="doro", user_input="x", seed=1)
    )
    assert not result.ok
    assert result.image is None
    assert result.error
    assert "ComfyUI" in result.error or "未连接" in result.error


def test_aspect_ratio_applied() -> None:
    service = _service(mock_force=True)
    result = service.generate(
        GenerateRequest(
            character_id="demo_pup",
            user_input="wagging",
            seed=3,
            aspect_ratio="16:9",
        )
    )
    assert result.ok
    assert result.image is not None
    assert result.image.size == (1344, 768)


def test_single_concurrency_lock() -> None:
    service = _service(mock_force=True)
    entered = threading.Event()
    release = threading.Event()
    original = service._generate_unlocked

    def slow(request: GenerateRequest):
        entered.set()
        release.wait(timeout=2.0)
        return original(request)

    service._generate_unlocked = slow  # type: ignore[method-assign]

    results: list[object] = []

    def worker() -> None:
        results.append(
            service.generate(GenerateRequest(character_id="doro", seed=1))
        )

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    assert entered.wait(timeout=1.0)
    t2.start()
    # 第二个线程应被锁挡住，尚未完成
    t2.join(timeout=0.2)
    assert t2.is_alive()
    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert len(results) == 2
    assert all(getattr(r, "ok", False) for r in results)
