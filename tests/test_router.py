"""后端自动路由优先级。"""

from __future__ import annotations

from dataclasses import dataclass

from PIL import Image

from dorofill.backends.base import (
    TASK_TEXT_TO_IMAGE,
    BackendGenerateRequest,
    BackendSupport,
)
from dorofill.models import CharacterPackage
from dorofill.runtime.modes import RuntimeMode
from dorofill.runtime.router import BackendRouter


@dataclass
class FakeBackend:
    backend_id: str
    healthy: bool = True
    support: bool = True
    reasons: tuple[str, ...] = ()

    def is_healthy(self) -> bool:
        return self.healthy

    def supports(self, character: CharacterPackage, task: str) -> BackendSupport:
        return BackendSupport(
            self.support and task == TASK_TEXT_TO_IMAGE,
            self.backend_id,
            reasons=self.reasons if not self.support else (),
            setup_steps=("configure me",) if not self.support else (),
        )

    def generate(self, request: BackendGenerateRequest) -> Image.Image:
        return Image.new("RGB", (8, 8), color=(1, 2, 3))


def _character() -> CharacterPackage:
    return CharacterPackage.from_json_dict(
        {
            "schema_version": 1,
            "id": "route_test",
            "display_name": "Route",
            "model": {
                "base_model": "x",
                "lora_path": "a.safetensors",
                "trigger_token": "t",
            },
            "prompt": {
                "template": "{trigger}, {base_prompt}, {user_prompt}",
                "base_prompt": "b",
            },
            "capabilities": {"text_to_image": True},
            "backends": {
                "local_comfyui": {
                    "workflow": "w.json",
                    "checkpoint_id": "c",
                    "lora_asset_id": "l",
                }
            },
        }
    )


def test_auto_prefers_local_when_ready() -> None:
    local = FakeBackend("local_diffusers", healthy=True, support=True)
    cloud = FakeBackend("cloud_huggingface", healthy=True, support=True)
    router = BackendRouter(local, cloud)
    d = router.select(_character(), mode=RuntimeMode.AUTO)
    assert d.backend is local
    assert "本地" in d.reason
    assert "Diffusers" in d.reason or "diffusers" in d.reason.lower()


def test_auto_falls_back_to_cloud() -> None:
    local = FakeBackend("local_diffusers", healthy=False, support=False)
    cloud = FakeBackend("cloud_huggingface", healthy=True, support=True)
    router = BackendRouter(local, cloud)
    d = router.select(_character(), mode=RuntimeMode.AUTO)
    assert d.backend is cloud
    assert "云" in d.reason


def test_auto_setup_when_neither() -> None:
    local = FakeBackend("local_diffusers", healthy=False, support=False)
    cloud = FakeBackend("cloud_huggingface", healthy=False, support=False)
    router = BackendRouter(local, cloud)
    d = router.select(_character(), mode=RuntimeMode.AUTO)
    assert d.needs_setup
    assert d.setup_steps
    assert not any("Comfy" in s for s in d.setup_steps)


def test_local_mode_does_not_silently_use_cloud() -> None:
    local = FakeBackend("local_diffusers", healthy=False, support=False)
    cloud = FakeBackend("cloud_huggingface", healthy=True, support=True)
    router = BackendRouter(local, cloud)
    d = router.select(_character(), mode=RuntimeMode.LOCAL)
    assert d.needs_setup
    assert d.backend is None
    assert not any("Comfy" in s for s in d.setup_steps)
