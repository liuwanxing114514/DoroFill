"""HF 云后端：无 LoRA 引用时不得支持；Key 不进异常文本。"""

from __future__ import annotations

import io

from PIL import Image

from dorofill.backends.base import TASK_TEXT_TO_IMAGE, BackendGenerateRequest
from dorofill.backends.huggingface import HuggingFaceInferenceBackend
from dorofill.credentials import SessionCredentialStore
from dorofill.models import CharacterPackage
from dorofill.prompt import PromptBuilder


def _char(*, with_lora_ref: bool) -> CharacterPackage:
    cloud = {
        "provider": "huggingface",
        "model": "org/demo-model",
        "lora_reference": "org/demo-lora" if with_lora_ref else None,
    }
    return CharacterPackage.from_json_dict(
        {
            "schema_version": 1,
            "id": "hf_char",
            "display_name": "HF",
            "model": {
                "base_model": "x",
                "lora_path": "a.safetensors",
                "trigger_token": "tok",
            },
            "prompt": {
                "template": "{trigger}, {base_prompt}, {user_prompt}",
                "base_prompt": "creature",
            },
            "capabilities": {"text_to_image": True},
            "backends": {
                "local_comfyui": {
                    "workflow": "w.json",
                    "checkpoint_id": "c",
                    "lora_asset_id": "l",
                },
                "cloud": cloud,
            },
        }
    )


def test_supports_requires_lora_reference() -> None:
    store = SessionCredentialStore()
    store.set("huggingface", "hf_secret")
    backend = HuggingFaceInferenceBackend(get_api_key=lambda: store.get("huggingface"))
    denied = backend.supports(_char(with_lora_ref=False), TASK_TEXT_TO_IMAGE)
    assert not denied.supported
    assert "lora_reference" in denied.summary()

    ok = backend.supports(_char(with_lora_ref=True), TASK_TEXT_TO_IMAGE)
    assert ok.supported


def test_generate_with_transport_mock() -> None:
    store = SessionCredentialStore()
    store.set("huggingface", "hf_secret")

    def transport(*, model, payload, api_key):  # noqa: ANN001
        assert api_key == "hf_secret"
        assert payload["parameters"]["lora"] == "org/demo-lora"
        buf = io.BytesIO()
        Image.new("RGB", (32, 32), color=(10, 20, 30)).save(buf, format="PNG")
        return buf.getvalue()

    backend = HuggingFaceInferenceBackend(
        get_api_key=lambda: store.get("huggingface"),
        transport=transport,
    )
    character = _char(with_lora_ref=True)
    prompt = PromptBuilder.build(character, user_input="wave")
    image = backend.generate(
        BackendGenerateRequest(
            character=character,
            prompt=prompt,
            width=32,
            height=32,
            seed=1,
            steps=4,
            guidance_scale=5.0,
            lora_weight=0.8,
        )
    )
    assert image.size == (32, 32)
