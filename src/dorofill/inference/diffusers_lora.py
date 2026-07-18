"""Thinnest Diffusers BF16 + single-LoRA session (M2.2 freeze recipe).

Wired via LocalDiffusersBackend + LocalEngine.DIFFUSERS; UI not yet.
"""

from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from PIL import Image

DEFAULT_LORA_WEIGHT = 1.0
LORA_WEIGHT_MIN = 0.0
LORA_WEIGHT_MAX = 1.0
DEFAULT_ADAPTER_NAME = "doro"
ALLOWED_DTYPE = "bfloat16"


@dataclass(frozen=True, slots=True)
class DiffusersPaths:
    checkpoint: Path
    config_dir: Path


@dataclass(frozen=True, slots=True)
class DiffusersGenerateRequest:
    prompt: str
    negative_prompt: str
    seed: int
    width: int
    height: int
    steps: int
    guidance_scale: float
    lora_weight: float | None = None


def resolve_lora_weight(weight: float | None) -> float:
    """Map None → default 1.0; reject out-of-range explicit weights."""
    if weight is None:
        return DEFAULT_LORA_WEIGHT
    value = float(weight)
    if value < LORA_WEIGHT_MIN or value > LORA_WEIGHT_MAX:
        raise ValueError(
            f"lora_weight must be in [{LORA_WEIGHT_MIN}, {LORA_WEIGHT_MAX}], got {value}"
        )
    return value


PipelineLoader = Callable[[Any, Path, Path, Any, Any], Any]


class DiffusersLoraSession:
    """One SDXL pipeline per process; at most one LoRA adapter.

    Fixed dtype=bfloat16 (no float16 fallback). Device defaults to cuda:0.
    """

    def __init__(
        self,
        paths: DiffusersPaths,
        *,
        dtype: str = ALLOWED_DTYPE,
        device: str = "cuda:0",
        adapter_name: str = DEFAULT_ADAPTER_NAME,
        pipeline_loader: PipelineLoader | None = None,
        torch_module: Any | None = None,
    ) -> None:
        if dtype != ALLOWED_DTYPE:
            raise ValueError(
                f"only dtype={ALLOWED_DTYPE!r} is supported; got {dtype!r} "
                "(float16 automatic fallback is forbidden)"
            )
        self._paths = DiffusersPaths(
            checkpoint=Path(paths.checkpoint),
            config_dir=Path(paths.config_dir),
        )
        self._dtype_name = dtype
        self._device_str = device
        self._adapter_name = adapter_name
        self._pipeline_loader = pipeline_loader
        self._torch_module = torch_module

        self._torch: Any | None = None
        self._device: Any | None = None
        self._dtype: Any | None = None
        self._pipe: Any | None = None
        self._pipeline_load_count = 0

        self._lora_path: Path | None = None
        self._lora_loaded = False
        self._lora_enabled = False
        self._lora_weight = DEFAULT_LORA_WEIGHT

    # --- public state -------------------------------------------------

    @property
    def pipeline_loaded(self) -> bool:
        return self._pipe is not None

    @property
    def lora_loaded(self) -> bool:
        return self._lora_loaded

    @property
    def lora_enabled(self) -> bool:
        return self._lora_enabled

    @property
    def lora_path(self) -> Path | None:
        return self._lora_path

    @property
    def current_lora_weight(self) -> float:
        return self._lora_weight

    @property
    def pipeline_load_count(self) -> int:
        """Test/diagnostic: how many times the base pipeline was constructed."""
        return self._pipeline_load_count

    # --- lifecycle ----------------------------------------------------

    def ensure_pipeline(self) -> None:
        if self._pipe is not None:
            return
        if not self._paths.checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint not found: {self._paths.checkpoint}")
        if not (self._paths.config_dir / "model_index.json").is_file():
            raise FileNotFoundError(
                f"config dir incomplete (missing model_index.json): {self._paths.config_dir}"
            )

        torch = self._resolve_torch()
        device = torch.device(self._device_str)
        dtype = torch.bfloat16
        self._torch = torch
        self._device = device
        self._dtype = dtype

        loader = self._pipeline_loader or _default_load_pipeline
        self._pipe = loader(
            torch,
            self._paths.checkpoint,
            self._paths.config_dir,
            dtype,
            device,
        )
        self._pipeline_load_count += 1

    def load_lora(self, lora_path: Path | str, *, adapter_name: str | None = None) -> None:
        path = Path(lora_path)
        if not path.is_file():
            raise FileNotFoundError(f"lora not found: {path}")

        name = adapter_name or self._adapter_name
        resolved = path.resolve()

        if self._lora_loaded:
            if self._lora_path is not None and self._lora_path.resolve() == resolved:
                return  # identical file → no-op
            raise RuntimeError(
                "a LoRA is already loaded; call unload_lora() before switching files "
                f"(current={self._lora_path}, requested={path})"
            )

        self.ensure_pipeline()
        assert self._pipe is not None
        self._adapter_name = name
        # Offline-safe: parent dir + weight_name (M2.2 recipe).
        self._pipe.load_lora_weights(
            str(path.parent),
            weight_name=path.name,
            adapter_name=name,
            local_files_only=True,
        )
        self._lora_path = resolved
        self._lora_loaded = True
        self._lora_enabled = True
        self._lora_weight = DEFAULT_LORA_WEIGHT
        self._apply_adapter_weight(self._lora_weight)

    def set_lora_weight(self, weight: float) -> None:
        if not self._lora_loaded:
            raise RuntimeError("set_lora_weight requires a loaded LoRA; call load_lora first")
        value = resolve_lora_weight(weight)
        self.ensure_pipeline()
        self._apply_adapter_weight(value)
        self._lora_weight = value
        self._lora_enabled = True

    def disable_lora(self) -> None:
        """Disable adapter effect without unloading weights.

        Prefers pipe.disable_lora() when available; otherwise sets adapter weight 0.0.
        State: lora_loaded=True, lora_enabled=False.
        """
        if not self._lora_loaded:
            return
        self.ensure_pipeline()
        assert self._pipe is not None
        disable = getattr(self._pipe, "disable_lora", None)
        if callable(disable):
            disable()
        else:
            self._apply_adapter_weight(0.0)
        self._lora_enabled = False

    def unload_lora(self) -> None:
        """Remove LoRA weights from the pipeline. Safe no-op if nothing loaded."""
        if not self._lora_loaded:
            return
        if self._pipe is not None:
            unload = getattr(self._pipe, "unload_lora_weights", None)
            if callable(unload):
                unload()
        self._lora_path = None
        self._lora_loaded = False
        self._lora_enabled = False
        self._lora_weight = DEFAULT_LORA_WEIGHT

    def generate(self, request: DiffusersGenerateRequest) -> Image.Image:
        self.ensure_pipeline()
        assert self._pipe is not None and self._torch is not None and self._device is not None

        weight = resolve_lora_weight(request.lora_weight)

        if self._lora_loaded and self._lora_enabled:
            self._apply_adapter_weight(weight)
            self._lora_weight = weight
        elif self._lora_loaded and not self._lora_enabled:
            # Keep disabled; do not silently re-enable via request weight.
            self.disable_lora()

        # Fresh Generator every call — never reuse a consumed RNG.
        generator = self._torch.Generator(device=self._device).manual_seed(int(request.seed))
        result = self._pipe(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            width=int(request.width),
            height=int(request.height),
            num_inference_steps=int(request.steps),
            guidance_scale=float(request.guidance_scale),
            generator=generator,
        )
        image = result.images[0]
        return image

    def release(self) -> dict[str, int | str]:
        """Drop pipeline + LoRA state and empty CUDA cache. Idempotent."""
        torch = self._torch
        before_alloc: int | str = "unsupported"
        before_reserved: int | str = "unsupported"
        if torch is not None:
            before_alloc = _mem_allocated(torch)
            before_reserved = _mem_reserved(torch)

        self._pipe = None
        self._lora_path = None
        self._lora_loaded = False
        self._lora_enabled = False
        self._lora_weight = DEFAULT_LORA_WEIGHT
        self._device = None
        self._dtype = None

        gc.collect()
        if torch is not None:
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass
            try:
                torch.cuda.synchronize()
            except Exception:
                pass

        after_alloc: int | str = "unsupported"
        after_reserved: int | str = "unsupported"
        if torch is not None:
            after_alloc = _mem_allocated(torch)
            after_reserved = _mem_reserved(torch)

        # Allow torch to be re-imported / re-bound on next ensure_pipeline.
        self._torch = None

        return {
            "memory_allocated_before_release": before_alloc,
            "memory_reserved_before_release": before_reserved,
            "memory_allocated_after_release": after_alloc,
            "memory_reserved_after_release": after_reserved,
        }

    # --- internals ----------------------------------------------------

    def _resolve_torch(self) -> Any:
        if self._torch_module is not None:
            return self._torch_module
        import torch

        return torch

    def _apply_adapter_weight(self, weight: float) -> None:
        assert self._pipe is not None
        set_adapters = getattr(self._pipe, "set_adapters", None)
        if not callable(set_adapters):
            raise RuntimeError("pipeline does not support set_adapters (PEFT backend required)")
        set_adapters([self._adapter_name], adapter_weights=[float(weight)])


def _default_load_pipeline(
    torch: Any,
    checkpoint: Path,
    config_dir: Path,
    dtype: Any,
    device: Any,
) -> Any:
    from diffusers import StableDiffusionXLPipeline

    pipe = StableDiffusionXLPipeline.from_single_file(
        str(checkpoint),
        config=str(config_dir),
        torch_dtype=dtype,
        local_files_only=True,
        use_safetensors=True,
    )
    return pipe.to(device)


def _mem_allocated(torch: Any) -> int | str:
    try:
        return int(torch.cuda.memory_allocated())
    except Exception:
        return "unsupported"


def _mem_reserved(torch: Any) -> int | str:
    try:
        return int(torch.cuda.memory_reserved())
    except Exception:
        return "unsupported"
