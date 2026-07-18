"""生成后端协议与本地/云适配器。"""

from dorofill.backends.base import BackendSupport, GenerationBackend
from dorofill.backends.huggingface import HuggingFaceInferenceBackend
from dorofill.backends.local_diffusers import LocalDiffusersBackend

__all__ = [
    "BackendSupport",
    "GenerationBackend",
    "HuggingFaceInferenceBackend",
    "LocalDiffusersBackend",
]

# MVP 唯一云提供商 id（与 character.json backends.cloud.provider 对齐）
CLOUD_PROVIDER_HF = "huggingface"
