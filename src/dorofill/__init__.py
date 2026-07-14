"""DoroFill 核心库：可插拔角色包与 Prompt 拼装（M0）。"""

from dorofill.models import CharacterPackage
from dorofill.prompt import BuiltPrompt, PromptBuilder
from dorofill.registry import CharacterRegistry, DiscoverResult

__all__ = [
    "BuiltPrompt",
    "CharacterPackage",
    "CharacterRegistry",
    "DiscoverResult",
    "PromptBuilder",
]

__version__ = "0.1.0"
