"""GenerationService：mock 路径、单并发、prompt_override（Diffusers-only）。"""

from __future__ import annotations

import threading
from pathlib import Path
from unittest.mock import patch

from dorofill.generation import GenerateRequest, GenerationService
from dorofill.prompt import BuiltPrompt
from dorofill.registry import CharacterRegistry
from dorofill.runtime.local_engine import LocalEngine

REPO_ROOT = Path(__file__).resolve().parents[1]
CHARACTERS_ROOT = REPO_ROOT / "characters"


def _service(**kwargs: object) -> GenerationService:
    registry = CharacterRegistry()
    registry.load(CHARACTERS_ROOT)
    return GenerationService(registry, **kwargs)  # type: ignore[arg-type]


def test_default_local_engine_is_diffusers() -> None:
    service = _service(mock_force=True)
    assert service.local_engine is LocalEngine.DIFFUSERS
    assert service.local_backend.backend_id == "local_diffusers"


def test_deprecated_comfy_kwargs_ignored() -> None:
    service = _service(
        mock_force=True,
        client=object(),
        workflow_root=REPO_ROOT,
        comfy_url="http://127.0.0.1:8188",
    )
    assert service.local_engine is LocalEngine.DIFFUSERS
    assert service.local_backend.backend_id == "local_diffusers"


def test_mock_force_generates_for_doro() -> None:
    service = _service(mock_force=True)
    result = service.generate(
        GenerateRequest(
            character_id="doro",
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
    assert result.prompt.character_id == "doro"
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
    err = result.error.lower()
    assert (
        "diffusers" in err
        or "本地" in result.error
        or "未配置" in result.error
        or "不可用" in result.error
    )
    assert "comfy" not in err


def test_aspect_ratio_applied() -> None:
    service = _service(mock_force=True)
    result = service.generate(
        GenerateRequest(
            character_id="doro",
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
    t2.join(timeout=0.2)
    assert t2.is_alive()
    release.set()
    t1.join(timeout=2.0)
    t2.join(timeout=2.0)
    assert len(results) == 2
    assert all(getattr(r, "ok", False) for r in results)


def test_prompt_override_preferred_over_builder() -> None:
    service = _service(mock_force=True)
    override = BuiltPrompt(
        positive="override positive text",
        negative="override negative text",
        character_id="doro",
        explanation="from preview",
    )
    with patch.object(service, "build_prompt") as build_spy:
        result = service.generate(
            GenerateRequest(
                character_id="doro",
                user_input="加班",
                seed=11,
                prompt_override=override,
            )
        )
        build_spy.assert_not_called()
    assert result.ok
    assert result.prompt.positive == "override positive text"
    assert result.prompt.negative == "override negative text"


def test_without_prompt_override_still_builds() -> None:
    service = _service(mock_force=True)
    with patch.object(
        service, "build_prompt", wraps=service.build_prompt
    ) as build_spy:
        result = service.generate(
            GenerateRequest(character_id="doro", user_input="加班", seed=12)
        )
        build_spy.assert_called_once()
    assert result.ok
    assert "working overtime" in result.prompt.positive
