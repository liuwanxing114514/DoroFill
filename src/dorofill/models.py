"""character.json 数据模型与校验（对齐 CHARACTER_PACKAGE_SPEC v1）。

加载期校验，运行期只读配置对象；不访问磁盘上的 LoRA/checkpoint 文件
（M0 允许占位路径）。
"""

from __future__ import annotations

import re
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# 协议常量（变更时同步 docs/CHARACTER_PACKAGE_SPEC.md）
# ---------------------------------------------------------------------------

SUPPORTED_SCHEMA_VERSIONS = frozenset({1})
ALLOWED_PROMPT_PLACEHOLDERS = frozenset(
    {"trigger", "base_prompt", "user_prompt", "emotion", "action"}
)
CHARACTER_ID_PATTERN = re.compile(r"^[a-z0-9_-]+$")

# defaults / LoRA 权重允许区间（SPEC §5）
WIDTH_RANGE = (256, 2048)
HEIGHT_RANGE = (256, 2048)
STEPS_RANGE = (1, 150)
GUIDANCE_RANGE = (0.0, 30.0)
LORA_WEIGHT_RANGE = (0.0, 2.0)

_PLACEHOLDER_RE = re.compile(r"\{([a-z_]+)\}")


def _blank_to_none(value: str | None) -> str | None:
    """空白字符串视为未配置，便于 JSON 的 null / \"\" 统一处理。"""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def _require_nonempty(value: str, field_name: str) -> str:
    if not value.strip():
        raise ValueError(f"{field_name} must be non-empty")
    return value


def _require_in_range(
    value: float, low: float, high: float, field_name: str
) -> None:
    if not low <= value <= high:
        raise ValueError(f"{field_name} must be in [{low}, {high}], got {value}")


class ModelConfig(BaseModel):
    """基础模型 + LoRA 绑定。路径/仓库声明在此，禁止散落在 UI。"""

    model_config = ConfigDict(extra="forbid")

    base_model: str
    base_model_revision: str | None = None
    lora_path: str | None = None
    lora_repo: str | None = None
    lora_weight_name: str | None = None
    lora_size_bytes: int | None = None
    lora_sha256: str | None = None
    trigger_token: str
    default_weight: float = 0.85

    @model_validator(mode="after")
    def _validate_lora_and_tokens(self) -> ModelConfig:
        path = _blank_to_none(self.lora_path)
        repo = _blank_to_none(self.lora_repo)
        # frozen=False 的 pydantic 模型在 after 校验里用 setattr 规范化字段
        self.lora_path = path
        self.lora_repo = repo

        # SPEC：本地路径与远程仓库至少其一，避免“无 LoRA 来源”
        if path is None and repo is None:
            raise ValueError(
                "model.lora_path and model.lora_repo: at least one must be set"
            )

        _require_in_range(
            self.default_weight, *LORA_WEIGHT_RANGE, "model.default_weight"
        )
        _require_nonempty(self.trigger_token, "model.trigger_token")
        _require_nonempty(self.base_model, "model.base_model")
        if self.base_model_revision is not None:
            self.base_model_revision = _require_nonempty(
                self.base_model_revision, "model.base_model_revision"
            )
        if self.lora_size_bytes is not None and self.lora_size_bytes <= 0:
            raise ValueError("model.lora_size_bytes must be positive")
        if self.lora_sha256 is not None:
            digest = self.lora_sha256.strip().lower()
            if not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise ValueError("model.lora_sha256 must be 64 hex characters")
            self.lora_sha256 = digest
        return self


class PromptConfig(BaseModel):
    """Prompt 模板与角色基础描述。"""

    model_config = ConfigDict(extra="forbid")

    template: str
    base_prompt: str
    negative_prompt: str = ""

    @field_validator("template")
    @classmethod
    def _only_allowed_placeholders(cls, value: str) -> str:
        _require_nonempty(value, "prompt.template")
        found = frozenset(_PLACEHOLDER_RE.findall(value))
        unknown = found - ALLOWED_PROMPT_PLACEHOLDERS
        if unknown:
            allowed = ", ".join(sorted(ALLOWED_PROMPT_PLACEHOLDERS))
            bad = ", ".join(sorted(unknown))
            raise ValueError(
                f"prompt.template unsupported placeholders: {bad}; "
                f"allowed: {allowed}"
            )
        return value

    @field_validator("base_prompt")
    @classmethod
    def _base_prompt_nonempty(cls, value: str) -> str:
        return _require_nonempty(value, "prompt.base_prompt")


class PresetsConfig(BaseModel):
    """情绪/动作预设：展示键（常为中文）→ 英文片段。"""

    model_config = ConfigDict(extra="forbid")

    emotions: dict[str, str] = Field(default_factory=dict)
    actions: dict[str, str] = Field(default_factory=dict)


class DefaultsConfig(BaseModel):
    """采样默认参数。"""

    model_config = ConfigDict(extra="forbid")

    width: int = 1024
    height: int = 1024
    steps: int = 28
    guidance_scale: float = 6.5
    sampler: str = "Euler a"

    @model_validator(mode="after")
    def _validate_ranges(self) -> DefaultsConfig:
        _require_in_range(self.width, *WIDTH_RANGE, "defaults.width")
        _require_in_range(self.height, *HEIGHT_RANGE, "defaults.height")
        _require_in_range(self.steps, *STEPS_RANGE, "defaults.steps")
        _require_in_range(
            self.guidance_scale, *GUIDANCE_RANGE, "defaults.guidance_scale"
        )
        _require_nonempty(self.sampler, "defaults.sampler")
        return self


class DistributionConfig(BaseModel):
    """角色资产的权利/分发状态；与核心代码许可证严格分离。"""

    model_config = ConfigDict(extra="forbid")

    status: str = "internal_eval_only"
    license_cleared: bool = False
    remote_asset_url: str | None = None
    notice: str = ""

    @field_validator("status")
    @classmethod
    def _status_nonempty(cls, value: str) -> str:
        return _require_nonempty(value, "distribution.status")


class CapabilitiesConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text_to_image: bool = True
    image_to_image: bool = False
    image_to_video: bool = False


class LocalComfyUIBackend(BaseModel):
    """本地 ComfyUI 映射：工作流与资产 ID，供后续 Router/ModelManager 使用。"""

    model_config = ConfigDict(extra="forbid")

    workflow: str
    checkpoint_id: str
    lora_asset_id: str

    @field_validator("workflow", "checkpoint_id", "lora_asset_id")
    @classmethod
    def _nonempty(cls, value: str) -> str:
        return _require_nonempty(value, "backends.local_comfyui field")


class CloudBackend(BaseModel):
    """云端/BYOK 映射。字段可为空占位，直至 M2.5 接入真实提供商。"""

    model_config = ConfigDict(extra="forbid")

    provider: str | None = None
    model: str | None = None
    lora_reference: str | None = None

    def is_configured(self) -> bool:
        """任一云字段非空即视为已声明可用云后端。"""
        return (
            _blank_to_none(self.provider) is not None
            or _blank_to_none(self.model) is not None
            or _blank_to_none(self.lora_reference) is not None
        )


class BackendsConfig(BaseModel):
    """至少一个可用后端：本地工作流，或已配置的 cloud。"""

    model_config = ConfigDict(extra="forbid")

    local_comfyui: LocalComfyUIBackend | None = None
    cloud: CloudBackend | None = None

    @model_validator(mode="after")
    def _require_usable_backend(self) -> BackendsConfig:
        has_local = self.local_comfyui is not None
        has_cloud = self.cloud is not None and self.cloud.is_configured()
        if has_local or has_cloud:
            return self

        if self.cloud is not None:
            raise ValueError(
                "backends.cloud is present but unconfigured, and "
                "backends.local_comfyui is missing"
            )
        raise ValueError(
            "backends must declare at least one usable backend "
            "(local_comfyui and/or configured cloud)"
        )


class CharacterPackage(BaseModel):
    """一份已通过校验的角色包（对应目录下的 character.json）。"""

    model_config = ConfigDict(extra="forbid")

    schema_version: int
    id: str
    display_name: str
    description: str = ""
    preview: str | None = None
    model: ModelConfig
    prompt: PromptConfig
    presets: PresetsConfig = Field(default_factory=PresetsConfig)
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    capabilities: CapabilitiesConfig
    backends: BackendsConfig
    distribution: DistributionConfig = Field(default_factory=DistributionConfig)

    # 由注册器注入，不属于 character.json
    package_dir: str | None = Field(default=None, exclude=True)

    JSON_SCHEMA_TITLE: ClassVar[str] = "DoroFillCharacterPackage"

    @field_validator("schema_version")
    @classmethod
    def _supported_schema(cls, value: int) -> int:
        if value not in SUPPORTED_SCHEMA_VERSIONS:
            supported = ", ".join(str(v) for v in sorted(SUPPORTED_SCHEMA_VERSIONS))
            raise ValueError(
                f"schema_version {value} is not supported; supported: {supported}"
            )
        return value

    @field_validator("id")
    @classmethod
    def _id_format(cls, value: str) -> str:
        if not CHARACTER_ID_PATTERN.fullmatch(value):
            raise ValueError(
                "id must match ^[a-z0-9_-]+$ "
                "(lowercase letters, digits, underscore, hyphen)"
            )
        return value

    @field_validator("display_name")
    @classmethod
    def _display_name_nonempty(cls, value: str) -> str:
        return _require_nonempty(value, "display_name")

    @model_validator(mode="after")
    def _capabilities_need_backend(self) -> CharacterPackage:
        # 声明支持的能力必须能落到某个后端映射上（本阶段仅检查文生图）
        if not self.capabilities.text_to_image:
            return self
        has_local = self.backends.local_comfyui is not None
        has_cloud = (
            self.backends.cloud is not None and self.backends.cloud.is_configured()
        )
        if not has_local and not has_cloud:
            raise ValueError(
                "capabilities.text_to_image requires local_comfyui or a "
                "configured cloud backend"
            )
        return self

    @classmethod
    def from_json_dict(
        cls, data: dict[str, Any], *, package_dir: str | None = None
    ) -> CharacterPackage:
        """从已解析的 JSON 对象构建；可选附带包目录绝对路径。"""
        package = cls.model_validate(data)
        if package_dir is not None:
            package.package_dir = package_dir
        return package

    @classmethod
    def json_schema(cls) -> dict[str, Any]:
        """导出 character.json 的 JSON Schema（供外部校验/文档）。"""
        schema = cls.model_json_schema()
        schema["title"] = cls.JSON_SCHEMA_TITLE
        return schema
