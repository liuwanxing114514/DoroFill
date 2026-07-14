"""Hugging Face Inference Providers BYOK 适配器（MVP 唯一云厂商）。

Key 由调用方从 SessionCredentialStore 注入，本模块不落盘、不写日志明文。
若角色未声明可用的 cloud.lora_reference，则 supports=False，
禁止退化为无角色普通文生图。
"""

from __future__ import annotations

import io
import json
import logging
from typing import Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from PIL import Image

from dorofill.backends.base import (
    TASK_TEXT_TO_IMAGE,
    BackendGenerateRequest,
    BackendSupport,
)
from dorofill.models import CharacterPackage

LOGGER = logging.getLogger(__name__)

PROVIDER_ID = "huggingface"
DEFAULT_ENDPOINT = "https://router.huggingface.co"


class HuggingFaceInferenceBackend:
    """调用 HF Inference Providers 的文生图。

    ``supports`` 要求 character.backends.cloud：
    - provider == huggingface
    - model 非空
    - lora_reference 非空（强制角色 LoRA；缺失则禁用生成）
    """

    backend_id = "cloud_huggingface"

    def __init__(
        self,
        *,
        get_api_key: Callable[[], str | None],
        endpoint: str = DEFAULT_ENDPOINT,
        timeout_sec: float = 120.0,
        # 测试注入：返回 PNG/JPEG bytes，跳过真实 HTTP
        transport: Callable[..., bytes] | None = None,
    ) -> None:
        self._get_api_key = get_api_key
        self.endpoint = endpoint.rstrip("/")
        self.timeout_sec = timeout_sec
        self._transport = transport

    def is_healthy(self) -> bool:
        return bool(self._get_api_key())

    def supports(
        self, character: CharacterPackage, task: str
    ) -> BackendSupport:
        if task != TASK_TEXT_TO_IMAGE:
            return BackendSupport(
                False,
                self.backend_id,
                reasons=(f"任务 {task} 暂不支持",),
            )
        if not character.capabilities.text_to_image:
            return BackendSupport(
                False,
                self.backend_id,
                reasons=(f"角色 {character.id} 未声明 text_to_image",),
            )

        cloud = character.backends.cloud
        setup = (
            "在 character.json 配置 backends.cloud.provider=huggingface",
            "填写 backends.cloud.model（Inference Providers 可用模型）",
            "填写 backends.cloud.lora_reference（角色 LoRA 引用；不可省略）",
            "在运行时设置中填写 Hugging Face API Key（仅会话内存）",
        )
        if cloud is None or not cloud.is_configured():
            return BackendSupport(
                False,
                self.backend_id,
                reasons=(f"角色 {character.id} 未配置 cloud 后端映射",),
                setup_steps=setup,
            )

        provider = (cloud.provider or "").strip().lower()
        if provider != PROVIDER_ID:
            return BackendSupport(
                False,
                self.backend_id,
                reasons=(
                    f"cloud.provider={cloud.provider!r} 不是 huggingface"
                    "（MVP 仅实现一个云适配器）",
                ),
                setup_steps=setup,
            )

        model = (cloud.model or "").strip()
        lora_ref = (cloud.lora_reference or "").strip()
        if not model:
            return BackendSupport(
                False,
                self.backend_id,
                reasons=("cloud.model 未填写",),
                setup_steps=setup,
            )
        if not lora_ref:
            # 硬约束：不得退化为无角色普通文生图
            return BackendSupport(
                False,
                self.backend_id,
                reasons=(
                    "cloud.lora_reference 未填写；"
                    "当前云后端无法保证加载角色 LoRA，已禁用生成",
                ),
                setup_steps=setup,
            )

        if not self._get_api_key():
            return BackendSupport(
                False,
                self.backend_id,
                reasons=("未配置 Hugging Face API Key",),
                setup_steps=(
                    "在「云 API」区域粘贴 Key（密码框，仅当前会话）",
                    "勿将 Key 写入配置文件或提交到 git",
                ),
            )

        return BackendSupport(True, self.backend_id)

    def generate(self, request: BackendGenerateRequest) -> Image.Image:
        support = self.supports(request.character, TASK_TEXT_TO_IMAGE)
        if not support.supported:
            raise RuntimeError(support.summary())

        cloud = request.character.backends.cloud
        assert cloud is not None
        model = (cloud.model or "").strip()
        lora_ref = (cloud.lora_reference or "").strip()
        api_key = self._get_api_key()
        if not api_key:
            raise RuntimeError("API Key missing")

        payload = {
            "inputs": request.prompt.positive,
            "parameters": {
                "negative_prompt": request.prompt.negative,
                "width": request.width,
                "height": request.height,
                "num_inference_steps": request.steps,
                "guidance_scale": request.guidance_scale,
                "seed": request.seed,
                # 显式携带角色 LoRA；提供商若不支持应报错，禁止去掉此项重试
                "lora": lora_ref,
                "lora_scale": request.lora_weight,
            },
        }
        raw = self._post_image(model, payload, api_key=api_key)
        return Image.open(io.BytesIO(raw)).convert("RGB")

    def _post_image(
        self, model: str, payload: dict, *, api_key: str
    ) -> bytes:
        if self._transport is not None:
            return self._transport(model=model, payload=payload, api_key=api_key)

        url = f"{self.endpoint}/hf-inference/models/{model}"
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "image/png, application/json",
        }
        req = Request(url, data=body, headers=headers, method="POST")
        try:
            with urlopen(req, timeout=self.timeout_sec) as resp:
                return resp.read()
        except HTTPError as exc:
            # 绝不把 Authorization / Key 带进异常文本
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
            except Exception:  # noqa: BLE001
                pass
            LOGGER.warning(
                "HF inference HTTP %s for model=%s", exc.code, model
            )
            raise RuntimeError(
                f"Hugging Face 推理失败 (HTTP {exc.code}): {detail or exc.reason}"
            ) from None
        except URLError as exc:
            LOGGER.warning("HF inference unreachable for model=%s", model)
            raise RuntimeError(
                f"Hugging Face 推理端点不可达: {exc.reason}"
            ) from None

    def __repr__(self) -> str:
        return (
            f"HuggingFaceInferenceBackend(endpoint={self.endpoint!r}, "
            f"has_key={bool(self._get_api_key())})"
        )
