"""后端路由：自动 / 本地 / 云；不静默失败。

AUTO 短路：本地可用则不再探测云，避免多余网络检查。
LOCAL = Diffusers only；AUTO = Diffusers → Cloud；无 Comfy fallback。
"""

from __future__ import annotations

from dataclasses import dataclass

from dorofill.backends.base import (
    TASK_TEXT_TO_IMAGE,
    BackendSupport,
    GenerationBackend,
)
from dorofill.errors import SetupRequired
from dorofill.models import CharacterPackage
from dorofill.runtime.modes import RuntimeMode


@dataclass(frozen=True, slots=True)
class RouteDecision:
    """路由结果；``backend`` 为 None 时表示需要配置向导。"""

    backend: GenerationBackend | None
    mode: RuntimeMode
    reason: str
    local_support: BackendSupport | None = None
    cloud_support: BackendSupport | None = None
    setup_steps: tuple[str, ...] = ()

    @property
    def needs_setup(self) -> bool:
        return self.backend is None

    def raise_if_setup(self) -> GenerationBackend:
        if self.backend is not None:
            return self.backend
        raise SetupRequired(self.reason, steps=self.setup_steps)


class BackendRouter:
    """优先级（AUTO）：可用本地 Diffusers → 已配置云 → 配置向导。"""

    def __init__(
        self,
        local: GenerationBackend,
        cloud: GenerationBackend | None = None,
    ) -> None:
        self.local = local
        self.cloud = cloud

    def select(
        self,
        character: CharacterPackage,
        task: str = TASK_TEXT_TO_IMAGE,
        *,
        mode: RuntimeMode = RuntimeMode.AUTO,
    ) -> RouteDecision:
        if mode is RuntimeMode.LOCAL:
            return self._select_local(character, task, mode)
        if mode is RuntimeMode.CLOUD:
            return self._select_cloud(character, task, mode)
        return self._select_auto(character, task, mode)

    def _select_local(
        self,
        character: CharacterPackage,
        task: str,
        mode: RuntimeMode,
    ) -> RouteDecision:
        local_sup = self.local.supports(character, task)
        if local_sup.supported and self.local.is_healthy():
            return RouteDecision(
                backend=self.local,
                mode=mode,
                reason="用户选择本地生成且 Diffusers 就绪",
                local_support=local_sup,
            )
        steps = local_sup.setup_steps or self._default_local_setup_steps()
        return RouteDecision(
            backend=None,
            mode=mode,
            reason="本地生成不可用：" + local_sup.summary(),
            local_support=local_sup,
            setup_steps=steps,
        )

    def _select_cloud(
        self,
        character: CharacterPackage,
        task: str,
        mode: RuntimeMode,
    ) -> RouteDecision:
        if self.cloud is None:
            return RouteDecision(
                backend=None,
                mode=mode,
                reason="云 API 不可用：未接入云适配器",
                setup_steps=("配置 Hugging Face API Key",),
            )
        cloud_sup = self.cloud.supports(character, task)
        if cloud_sup.supported and self.cloud.is_healthy():
            return RouteDecision(
                backend=self.cloud,
                mode=mode,
                reason="用户选择云 API 且已配置可用",
                cloud_support=cloud_sup,
            )
        return RouteDecision(
            backend=None,
            mode=mode,
            reason="云 API 不可用：" + cloud_sup.summary(),
            cloud_support=cloud_sup,
            setup_steps=cloud_sup.setup_steps
            or ("配置 Hugging Face API Key",),
        )

    def _select_auto(
        self,
        character: CharacterPackage,
        task: str,
        mode: RuntimeMode,
    ) -> RouteDecision:
        local_sup = self.local.supports(character, task)
        if local_sup.supported and self.local.is_healthy():
            return RouteDecision(
                backend=self.local,
                mode=mode,
                reason="自动：本地 Diffusers 可用",
                local_support=local_sup,
            )

        cloud_sup: BackendSupport | None = None
        if self.cloud is not None:
            cloud_sup = self.cloud.supports(character, task)
            if cloud_sup.supported and self.cloud.is_healthy():
                return RouteDecision(
                    backend=self.cloud,
                    mode=mode,
                    reason="自动：本地 Diffusers 不可用，改用已配置云后端",
                    local_support=local_sup,
                    cloud_support=cloud_sup,
                )

        steps: list[str] = []
        if local_sup.setup_steps:
            steps.extend(local_sup.setup_steps)
        if cloud_sup is not None and cloud_sup.setup_steps:
            steps.append("--- 或配置云 API ---")
            steps.extend(cloud_sup.setup_steps)
        if not steps:
            steps.extend(self._default_auto_setup_steps())
        cloud_part = f"；云={cloud_sup.summary()}" if cloud_sup is not None else ""
        return RouteDecision(
            backend=None,
            mode=mode,
            reason=(
                "自动路由失败：本地与云均不可用。"
                f" 本地={local_sup.summary()}{cloud_part}"
            ),
            local_support=local_sup,
            cloud_support=cloud_sup,
            setup_steps=tuple(steps),
        )

    def _default_local_setup_steps(self) -> tuple[str, ...]:
        return (
            "确认 Diffusers checkpoint 与 config_dir 已配置且文件存在",
            "确认角色包 model.lora_path 指向有效 LoRA",
            "或改用「云 API」并配置 Key",
        )

    def _default_auto_setup_steps(self) -> list[str]:
        return [
            "确认 Diffusers checkpoint / config_dir / 角色 LoRA 就绪",
            "或在运行时设置中填写云 API Key，并配置角色 cloud.lora_reference",
        ]
