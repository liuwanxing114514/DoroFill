"""DoroFill 核心库：可插拔角色包、Prompt 拼装与本地文生图（M0 + M2）。"""

from dorofill.generation import ASPECT_RATIOS, GenerateRequest, GenerateResult, GenerationService
from dorofill.models import CharacterPackage
from dorofill.normalize import NormalizedInput, normalize_user_input
from dorofill.prompt import BuiltPrompt, PromptBuilder
from dorofill.registry import CharacterRegistry, DiscoverResult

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
    "normalize_user_input",
]

__version__ = "0.2.0"
