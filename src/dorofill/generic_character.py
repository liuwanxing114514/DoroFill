"""未匹配到专属角色时的通用 Prompt 角色包（无任何现有角色约束）。"""

from __future__ import annotations

from dorofill.models import (
    BackendsConfig,
    CapabilitiesConfig,
    CharacterPackage,
    DefaultsConfig,
    DistributionConfig,
    MatchingConfig,
    ModelConfig,
    PresetsConfig,
    PromptConfig,
)

GENERIC_CHARACTER_ID = "__generic__"


def build_generic_character_package() -> CharacterPackage:
    """安全兜底角色：通用场景/动作仍可由 normalize 生效，无四足/发型/禁手指等。"""
    return CharacterPackage(
        schema_version=1,
        id=GENERIC_CHARACTER_ID,
        display_name="通用",
        description="未识别专属角色配置时的通用优化",
        model=ModelConfig(
            base_model="generic",
            lora_path="generic.safetensors",
            trigger_token="character",
            default_weight=0.8,
        ),
        prompt=PromptConfig(
            template="{trigger}, {base_prompt}, {user_prompt}, {action}, {emotion}",
            base_prompt="a character",
            negative_prompt="text, watermark, logo",
            appearance_labels_zh=[],
            presentation_labels_zh=[],
        ),
        presets=PresetsConfig(
            emotions={
                "开心": "happy expression",
                "难过": "sad expression",
                "生气": "angry expression",
            },
            actions={
                "无指定动作": "",
            },
        ),
        defaults=DefaultsConfig(),
        capabilities=CapabilitiesConfig(text_to_image=True),
        backends=BackendsConfig(),
        distribution=DistributionConfig(status="runtime_generic"),
        matching=MatchingConfig(),
    )
