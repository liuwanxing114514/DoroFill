"""Local Diffusers readiness (no external HTTP / ComfyUI)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dorofill.inference.diffusers_lora import DiffusersPaths
from dorofill.models import CharacterPackage


@dataclass(frozen=True, slots=True)
class CapabilityReport:
    """Structured local-backend readiness for UI / GenerateResult."""

    healthy: bool
    checkpoint_ok: bool
    lora_ok: bool
    checkpoint_name: str | None = None
    lora_name: str | None = None
    messages: tuple[str, ...] = ()
    ready: bool = False

    def summary(self) -> str:
        if self.ready:
            return (
                f"本地就绪: checkpoint={self.checkpoint_name}, "
                f"lora={self.lora_name}"
            )
        return "；".join(self.messages) if self.messages else "本地未就绪"


@dataclass(slots=True)
class LocalCapabilityChecker:
    """Check Diffusers paths + character package LoRA (filesystem only)."""

    paths: DiffusersPaths | None = None

    def check_character(
        self,
        character: CharacterPackage,
        *,
        require_lora_file: bool = True,
        skip_network: bool = False,  # noqa: ARG002 — API compat; always offline
    ) -> CapabilityReport:
        messages: list[str] = []

        if not character.capabilities.text_to_image:
            return _fail(f"角色 {character.id} 未声明 text_to_image")

        checkpoint_ok = False
        checkpoint_name: str | None = None
        if self.paths is not None:
            ckpt = Path(self.paths.checkpoint)
            checkpoint_name = ckpt.name
            checkpoint_ok = ckpt.is_file() and (
                Path(self.paths.config_dir) / "model_index.json"
            ).is_file()
            if not ckpt.is_file():
                messages.append(f"checkpoint 缺失: {ckpt}")
            elif not (Path(self.paths.config_dir) / "model_index.json").is_file():
                messages.append(
                    f"config_dir 缺少 model_index.json: {self.paths.config_dir}"
                )
        else:
            messages.append("未配置 Diffusers checkpoint / config_dir")

        lora_ok = False
        lora_name: str | None = None
        lora_rel = (character.model.lora_path or "").strip()
        if not lora_rel:
            messages.append("model.lora_path 为空")
        else:
            lora_name = Path(lora_rel).name
            package_dir = (character.package_dir or "").strip()
            if package_dir:
                lora_path = Path(package_dir) / lora_rel
                lora_ok = lora_path.is_file()
                if not lora_ok and require_lora_file:
                    messages.append(f"LoRA 缺失: {lora_path}")
                elif not require_lora_file:
                    lora_ok = True
            elif require_lora_file:
                messages.append("package_dir 缺失，无法解析 LoRA")
            else:
                lora_ok = True

        healthy = checkpoint_ok
        ready = healthy and lora_ok and not messages
        if ready:
            messages = []
        return CapabilityReport(
            healthy=healthy,
            checkpoint_ok=checkpoint_ok,
            lora_ok=lora_ok,
            checkpoint_name=checkpoint_name,
            lora_name=lora_name,
            messages=tuple(messages),
            ready=ready,
        )


def _fail(message: str) -> CapabilityReport:
    return CapabilityReport(
        healthy=False,
        checkpoint_ok=False,
        lora_ok=False,
        messages=(message,),
        ready=False,
    )


# Backward-compatible alias used by older call sites / tests.
CapabilityChecker = LocalCapabilityChecker
