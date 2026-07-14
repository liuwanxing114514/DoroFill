"""DoroFill 核心库：角色包、Prompt、本地/云路由与模型管理（M0–M2.5）。"""

from dorofill.credentials import SessionCredentialStore
from dorofill.generation import ASPECT_RATIOS, GenerateRequest, GenerateResult, GenerationService
from dorofill.models import CharacterPackage
from dorofill.normalize import NormalizedInput, normalize_user_input
from dorofill.prompt import BuiltPrompt, PromptBuilder
from dorofill.registry import CharacterRegistry, DiscoverResult
from dorofill.runtime.modes import RuntimeMode

__all__ = [
    "ASPECT_RATIOS",
    "BuiltPrompt",
    "CharacterPackage",
    "CharacterRegistry",
    "DiscoverResult",
    "GenerateRequest",
    "GenerateResult",
    "GenerationService",
    "NormalizedInput",
    "PromptBuilder",
    "RuntimeMode",
    "SessionCredentialStore",
    "normalize_user_input",
]

__version__ = "0.3.0"
