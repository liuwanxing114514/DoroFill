"""DoroFill 核心库：角色包、Prompt、本地/云路由、模型管理与加字导出（M0–M3）。"""

from dorofill.credentials import SessionCredentialStore
from dorofill.export_config import ExportConfig, load_export_config
from dorofill.export_io import LocalHistoryStore, WATERMARK_ENABLED
from dorofill.generation import ASPECT_RATIOS, GenerateRequest, GenerateResult, GenerationService
from dorofill.models import CharacterPackage
from dorofill.normalize import NormalizedInput, normalize_user_input
from dorofill.prompt import BuiltPrompt, PromptBuilder
from dorofill.registry import CharacterRegistry, DiscoverResult
from dorofill.runtime.local_engine import LocalEngine
from dorofill.runtime.modes import RuntimeMode
from dorofill.text_overlay import TextOverlayRequest, apply_text_overlay

__all__ = [
    "ASPECT_RATIOS",
    "BuiltPrompt",
    "CharacterPackage",
    "CharacterRegistry",
    "DiscoverResult",
    "ExportConfig",
    "GenerateRequest",
    "GenerateResult",
    "GenerationService",
    "LocalEngine",
    "LocalHistoryStore",
    "NormalizedInput",
    "PromptBuilder",
    "RuntimeMode",
    "SessionCredentialStore",
    "TextOverlayRequest",
    "WATERMARK_ENABLED",
    "apply_text_overlay",
    "load_export_config",
    "normalize_user_input",
]

__version__ = "0.6.5"
