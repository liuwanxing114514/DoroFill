"""ComfyUI 客户端与能力检查（纯 mock，无真实服务）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from dorofill.comfyui.capability import (
    CapabilityChecker,
    match_asset_name,
    resolve_lora,
)
from dorofill.comfyui.client import ComfyUIClient, ComfyUIError
from dorofill.comfyui.workflow import inject_txt2img_params, load_workflow
from dorofill.registry import CharacterRegistry

REPO_ROOT = Path(__file__).resolve().parents[1]
CHARACTERS_ROOT = REPO_ROOT / "characters"
WORKFLOW = REPO_ROOT / "workflows" / "sdxl_lora.json"


def test_match_asset_name_candidates() -> None:
    available = ["foo.safetensors", "animagine-xl-4.0.safetensors"]
    assert (
        match_asset_name(
            "animagine-xl-4",
            available,
            ("animagine-xl-4.0.safetensors",),
        )
        == "animagine-xl-4.0.safetensors"
    )


def test_load_and_inject_workflow() -> None:
    template = load_workflow(WORKFLOW)
    filled = inject_txt2img_params(
        template,
        checkpoint_name="ckpt.safetensors",
        lora_name="lora.safetensors",
        lora_weight=0.7,
        positive="pos",
        negative="neg",
        width=896,
        height=1152,
        seed=123,
        steps=20,
        cfg=5.5,
    )
    # 原模板不被改
    assert template["6"]["inputs"]["text"] == "POSITIVE_PROMPT"
    assert filled["6"]["inputs"]["text"] == "pos"
    assert filled["7"]["inputs"]["text"] == "neg"
    assert filled["4"]["inputs"]["ckpt_name"] == "ckpt.safetensors"
    assert filled["10"]["inputs"]["lora_name"] == "lora.safetensors"
    assert filled["10"]["inputs"]["strength_model"] == 0.7
    assert filled["5"]["inputs"]["width"] == 896
    assert filled["3"]["inputs"]["seed"] == 123


def test_client_health_and_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    client = ComfyUIClient(base_url="http://127.0.0.1:8188")

    def fake_request(
        method: str,
        path: str,
        *,
        data: bytes | None = None,
        headers: Any = None,
        timeout: float | None = None,
    ) -> bytes:
        if path == "/system_stats":
            return json.dumps({"system": {"comfyui_version": "test"}}).encode()
        if path == "/models/checkpoints":
            return json.dumps(["animagine-xl-4.0.safetensors"]).encode()
        if path == "/models/loras":
            return json.dumps(["lora.safetensors"]).encode()
        if path == "/prompt":
            return json.dumps({"prompt_id": "abc"}).encode()
        if path.startswith("/history/"):
            return json.dumps(
                {
                    "abc": {
                        "status": {"completed": True, "status_str": "success"},
                        "outputs": {
                            "9": {
                                "images": [
                                    {
                                        "filename": "out.png",
                                        "subfolder": "",
                                        "type": "output",
                                    }
                                ]
                            }
                        },
                    }
                }
            ).encode()
        if path.startswith("/view?"):
            return b"fake-image-bytes"
        raise AssertionError(f"unexpected path {path}")

    monkeypatch.setattr(client, "_request", fake_request)
    assert client.health_check() is True
    assert client.list_checkpoints() == ["animagine-xl-4.0.safetensors"]
    assert client.queue_prompt({"1": {}}) == "abc"
    refs = client.wait_for_images("abc", timeout_sec=1.0)
    assert refs[0].filename == "out.png"
    assert client.download_image(refs[0]) == b"fake-image-bytes"


def test_client_unreachable(monkeypatch: pytest.MonkeyPatch) -> None:
    client = ComfyUIClient(base_url="http://127.0.0.1:9")

    def boom(*_a: Any, **_k: Any) -> bytes:
        raise ComfyUIError("unreachable")

    monkeypatch.setattr(client, "_request", boom)
    assert client.health_check() is False


def test_capability_ready_with_mocked_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = CharacterRegistry()
    registry.load(CHARACTERS_ROOT)
    doro = registry.get("doro")

    client = ComfyUIClient()
    monkeypatch.setattr(client, "health_check", lambda: True)
    monkeypatch.setattr(
        client,
        "list_checkpoints",
        lambda: ["animagine-xl-4.0.safetensors"],
    )
    monkeypatch.setattr(
        client,
        "list_loras",
        lambda: ["doro_m4_v1_rank16_step1500.safetensors"],
    )

    checker = CapabilityChecker(client, REPO_ROOT)
    report = checker.check_character(doro, require_lora_file=True)
    assert report.healthy is True
    assert report.workflow_ok is True
    assert report.checkpoint_ok is True
    assert report.lora_ok is True
    assert report.ready is True


def test_resolve_lora_placeholder_without_file() -> None:
    registry = CharacterRegistry()
    registry.load(CHARACTERS_ROOT)
    pup = registry.get("demo_pup")
    name, ok, msg = resolve_lora(pup, [], require_file=False)
    assert name == "placeholder.safetensors"
    assert ok is True
    assert msg is not None
