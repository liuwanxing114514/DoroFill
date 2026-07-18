"""Local Diffusers BF16 + single-LoRA backend (sole local engine since M2.6)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

from PIL import Image

from dorofill.backends.base import (
    TASK_TEXT_TO_IMAGE,
    BackendGenerateRequest,
    BackendSupport,
)
from dorofill.inference.diffusers_lora import (
    LORA_WEIGHT_MAX,
    LORA_WEIGHT_MIN,
    DiffusersGenerateRequest,
    DiffusersLoraSession,
    DiffusersPaths,
)
from dorofill.models import CharacterPackage

DEFAULT_COMPATIBLE_BASE_SUBSTRINGS: tuple[str, ...] = (
    "animagine",
    "stable-diffusion-xl",
    "sdxl",
)


def resolve_character_lora_file(
    character: CharacterPackage,
    *,
    frozen_path: str | Path | None = None,
    search_dirs: list[Path] | None = None,
) -> Path:
    """Resolve LoRA via unified helper; raise FileNotFoundError if missing."""
    from dorofill.persistence.lora_resolve import resolve_lora_file

    result = resolve_lora_file(
        character,
        frozen_path=frozen_path,
        search_dirs=search_dirs,
    )
    if result.path is None:
        raise FileNotFoundError(
            f"character {character.id}: LoRA file not found "
            f"(basename={result.basename!r})"
        )
    return result.path


def validate_diffusers_lora_weight(weight: float) -> float:
    """Final weight from BackendGenerateRequest; no default re-application."""
    value = float(weight)
    if value < LORA_WEIGHT_MIN or value > LORA_WEIGHT_MAX:
        raise ValueError(
            f"lora_weight must be in [{LORA_WEIGHT_MIN}, {LORA_WEIGHT_MAX}] "
            f"for local_diffusers, got {value}"
        )
    return value


class LocalDiffusersBackend:
    """GenerationBackend wrapping a reused DiffusersLoraSession.

    Checkpoint/config are injected via ``DiffusersPaths`` (not hardcoded).
    Does not fall back to cloud (router owns AUTO fallback).
    """

    backend_id = "local_diffusers"

    def __init__(
        self,
        paths: DiffusersPaths,
        *,
        device: str = "cuda:0",
        session: DiffusersLoraSession | None = None,
        require_cuda: bool = True,
        compatible_base_substrings: tuple[str, ...] = DEFAULT_COMPATIBLE_BASE_SUBSTRINGS,
        base_model_compatibility: Callable[[str], bool] | None = None,
        inference_lock: threading.RLock | None = None,
    ) -> None:
        self._paths = DiffusersPaths(
            checkpoint=Path(paths.checkpoint),
            config_dir=Path(paths.config_dir),
        )
        self._device = device
        self._require_cuda = require_cuda
        self._compatible_base_substrings = compatible_base_substrings
        self._base_model_compatibility = base_model_compatibility
        self._inference_lock = inference_lock
        self._session = session or DiffusersLoraSession(
            self._paths,
            device=device,
        )

    def set_inference_lock(self, lock: threading.RLock | None) -> None:
        self._inference_lock = lock

    @property
    def session(self) -> DiffusersLoraSession:
        return self._session

    @property
    def paths(self) -> DiffusersPaths:
        return self._paths

    def is_healthy(self) -> bool:
        """Static readiness only — never touches torch.cuda / HIP init."""
        if not self._paths.checkpoint.is_file():
            return False
        if not (self._paths.config_dir / "model_index.json").is_file():
            return False
        # Session object must exist; pipeline may still be lazy-unloaded.
        return self._session is not None

    def probe_runtime(self) -> dict[str, object]:
        """Explicit GPU/runtime probe. Caller-owned; not used by is_healthy()."""
        import torch

        info: dict[str, object] = {
            "require_cuda": self._require_cuda,
            "device": self._device,
            "torch": getattr(torch, "__version__", None),
            "hip": getattr(getattr(torch, "version", None), "hip", None),
        }
        try:
            info["cuda_is_available"] = bool(torch.cuda.is_available())
            info["device_count"] = int(torch.cuda.device_count())
            if info["device_count"]:
                info["device_name_0"] = torch.cuda.get_device_name(0)
        except Exception as exc:  # noqa: BLE001 — probe must report failure
            info["probe_error"] = f"{type(exc).__name__}: {exc}"
        return info

    def supports(
        self, character: CharacterPackage, task: str
    ) -> BackendSupport:
        if task != TASK_TEXT_TO_IMAGE:
            return BackendSupport(
                False,
                self.backend_id,
                reasons=(f"任务 {task} 暂不支持",),
                setup_steps=("当前仅支持 text_to_image",),
            )
        if not character.capabilities.text_to_image:
            return BackendSupport(
                False,
                self.backend_id,
                reasons=(f"角色 {character.id} 未声明 text_to_image",),
            )

        reasons: list[str] = []
        steps: list[str] = []

        if not (character.model.lora_path or "").strip():
            reasons.append("model.lora_path 为空（本后端仅支持本地 LoRA 文件）")
            steps.append("在 character.json 中配置 model.lora_path")
        if not (character.package_dir or "").strip():
            reasons.append("package_dir 缺失，无法解析 LoRA 路径")
            steps.append("通过 CharacterRegistry 加载角色包以注入 package_dir")

        if not reasons:
            try:
                resolve_character_lora_file(character)
            except FileNotFoundError as exc:
                reasons.append(str(exc))
                steps.append("将 LoRA 放到角色包目录，或修正 model.lora_path")

        if not self._paths.checkpoint.is_file():
            reasons.append(f"checkpoint 不存在: {self._paths.checkpoint}")
            steps.append("注入已验证的 DiffusersPaths.checkpoint")
        if not (self._paths.config_dir / "model_index.json").is_file():
            reasons.append(
                f"config_dir 缺少 model_index.json: {self._paths.config_dir}"
            )
            steps.append("注入已验证的 DiffusersPaths.config_dir")

        base = (character.model.base_model or "").strip()
        if not base:
            reasons.append("model.base_model 为空")
        elif not self._is_base_compatible(base):
            reasons.append(
                f"base_model 不在当前 Diffusers 兼容范围: {base}"
            )
            steps.append(
                "使用 Animagine XL / SDXL 角色，或注入 base_model_compatibility"
            )

        if reasons:
            return BackendSupport(
                False,
                self.backend_id,
                reasons=tuple(reasons),
                setup_steps=tuple(steps) if steps else (),
            )
        return BackendSupport(True, self.backend_id)

    def generate(self, request: BackendGenerateRequest) -> Image.Image:
        weight = validate_diffusers_lora_weight(request.lora_weight)
        lora_path = resolve_character_lora_file(
            request.character,
            frozen_path=request.lora_path,
        )
        req = DiffusersGenerateRequest(
            prompt=request.prompt.positive,
            negative_prompt=request.prompt.negative,
            seed=int(request.seed),
            width=int(request.width),
            height=int(request.height),
            steps=int(request.steps),
            guidance_scale=float(request.guidance_scale),
            lora_weight=weight,
        )
        lock = self._inference_lock
        if lock is not None:
            with lock:
                return self._generate_locked(lora_path, req)
        return self._generate_locked(lora_path, req)

    def _generate_locked(
        self, lora_path: Path, req: DiffusersGenerateRequest
    ) -> Image.Image:
        self._ensure_lora_loaded(lora_path)
        formal = getattr(self._session, "generate_with_attached_pipeline", None)
        if callable(formal):
            return formal(req)  # type: ignore[no-any-return]
        return self._session.generate(req)

    def release(self) -> dict[str, int | str]:
        """Idempotent VRAM/pipeline release via the owned session."""
        return self._session.release()

    def close(self) -> dict[str, int | str]:
        return self.release()

    def _ensure_lora_loaded(self, lora_path: Path) -> None:
        resolved = lora_path.resolve()
        current = self._session.lora_path
        if self._session.lora_loaded and current is not None:
            if current.resolve() == resolved:
                return
            self._session.unload_lora()
        self._session.load_lora(resolved)

    def _is_base_compatible(self, base_model: str) -> bool:
        if self._base_model_compatibility is not None:
            return bool(self._base_model_compatibility(base_model))
        low = base_model.lower()
        return any(token in low for token in self._compatible_base_substrings)
