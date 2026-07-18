"""Thinnest Diffusers BF16 + single-LoRA session (M2.2 freeze recipe).

Pipeline lifecycle is split into build (local candidate) vs attach (shared).
Lifecycle authority for loading/preload lives in PipelineRuntime; this module
only holds the attached pipe and LoRA state for execution.
"""

from __future__ import annotations

import gc
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from PIL import Image

LOGGER = logging.getLogger(__name__)

DEFAULT_LORA_WEIGHT = 1.0
LORA_WEIGHT_MIN = 0.0
LORA_WEIGHT_MAX = 1.0
DEFAULT_ADAPTER_NAME = "doro"
ALLOWED_DTYPE = "bfloat16"
BUILD_CONFIG_VERSION = "sdxl_single_file_bf16_v1"
WARMUP_PROMPT = "warmup"
WARMUP_NEGATIVE = ""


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


@dataclass(frozen=True, slots=True)
class WarmupResult:
    attempted: bool
    succeeded: bool
    skipped_reason: str | None = None
    width: int | None = None
    height: int | None = None
    elapsed_ms: float | None = None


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
    """One attached SDXL pipeline; at most one LoRA adapter on that instance.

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
        self._formal_inference_count = 0

        self._attached_identity: str | None = None
        self._attached_generation: int | None = None

        self._lora_path: Path | None = None
        self._lora_loaded = False
        self._lora_enabled = False
        self._lora_weight = DEFAULT_LORA_WEIGHT
        self._lora_bound_generation: int | None = None

    # --- public state -------------------------------------------------

    @property
    def paths(self) -> DiffusersPaths:
        return self._paths

    @property
    def device_str(self) -> str:
        return self._device_str

    @property
    def dtype_name(self) -> str:
        return self._dtype_name

    @property
    def pipeline_loaded(self) -> bool:
        return self._pipe is not None

    @property
    def attached_identity(self) -> str | None:
        return self._attached_identity

    @property
    def attached_generation(self) -> int | None:
        return self._attached_generation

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
    def lora_bound_generation(self) -> int | None:
        return self._lora_bound_generation

    @property
    def current_lora_weight(self) -> float:
        return self._lora_weight

    @property
    def pipeline_load_count(self) -> int:
        """How many times a base pipeline was constructed (build_pipeline)."""
        return self._pipeline_load_count

    @property
    def formal_inference_count(self) -> int:
        """Formal generate calls only; warmup must not increment this."""
        return self._formal_inference_count

    def get_attached_pipeline(self) -> Any | None:
        return self._pipe

    # --- build / attach / detach / dispose ----------------------------

    def build_pipeline(self) -> Any:
        """Construct a local candidate pipeline. Does not write ``_pipe``."""
        if not self._paths.checkpoint.is_file():
            raise FileNotFoundError(f"checkpoint not found: {self._paths.checkpoint}")
        if not (self._paths.config_dir / "model_index.json").is_file():
            raise FileNotFoundError(
                f"config dir incomplete (missing model_index.json): {self._paths.config_dir}"
            )

        torch = self._resolve_torch()
        device = torch.device(self._device_str)
        dtype = torch.bfloat16
        # Bind torch/device for later generate; safe even before attach.
        self._torch = torch
        self._device = device
        self._dtype = dtype

        t0 = time.perf_counter()
        loader = self._pipeline_loader or _default_build_pipeline
        pipe = loader(
            torch,
            self._paths.checkpoint,
            self._paths.config_dir,
            dtype,
            device,
        )
        self._pipeline_load_count += 1
        LOGGER.info(
            "pipeline_create_ms=%.1f device_type=%s",
            (time.perf_counter() - t0) * 1000.0,
            self._device_str.split(":", 1)[0],
        )
        return pipe

    def attach_pipeline(
        self,
        pipe: Any,
        *,
        identity: str,
        generation: int,
    ) -> Any | None:
        """O(1) reference swap. Returns previous attached pipe if any.

        Must not perform GPU sync, empty_cache, file I/O, or adapter teardown.
        """
        old = self._pipe
        self._pipe = pipe
        self._attached_identity = identity
        self._attached_generation = int(generation)
        # New pipeline instance: LoRA cache is invalid even if path unchanged.
        self._reset_lora_fields()
        return old

    def detach_pipeline(self) -> Any | None:
        """Detach current shared pipe without disposing it."""
        pipe = self._pipe
        self._pipe = None
        self._attached_identity = None
        self._attached_generation = None
        self._reset_lora_fields()
        return pipe

    def dispose_pipeline(self, pipe: Any) -> None:
        """Release a specific pipeline instance. Does not touch attached ``_pipe``."""
        if pipe is None:
            return
        try:
            # Drop common heavy attrs if present; never touch self._pipe.
            for attr in ("unet", "vae", "text_encoder", "text_encoder_2", "scheduler"):
                if hasattr(pipe, attr):
                    try:
                        setattr(pipe, attr, None)
                    except Exception:  # noqa: BLE001
                        pass
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning(
                "dispose_pipeline failed: %s: %s",
                type(exc).__name__,
                exc,
            )
        try:
            gc.collect()
        except Exception:  # noqa: BLE001
            pass

    def ensure_pipeline(self) -> None:
        """Defensive helper: attach a freshly built pipe only if none attached.

        Not a second single-flight loader; Runtime owns preload concurrency.
        """
        if self._pipe is not None:
            return
        pipe = self.build_pipeline()
        self.attach_pipeline(
            pipe,
            identity="legacy_ensure",
            generation=0,
        )

    # --- warmup (candidate only) --------------------------------------

    def warmup_pipeline(self, candidate: Any) -> WarmupResult:
        """Low-cost warmup on a candidate. Does not attach or count as formal inference."""
        if candidate is None:
            return WarmupResult(
                attempted=False,
                succeeded=False,
                skipped_reason="no_candidate",
            )
        sizes = _warmup_sizes(candidate)
        t0 = time.perf_counter()
        last_err: str | None = None
        for width, height in sizes:
            try:
                kwargs: dict[str, Any] = {
                    "prompt": WARMUP_PROMPT,
                    "negative_prompt": WARMUP_NEGATIVE,
                    "width": int(width),
                    "height": int(height),
                    "num_inference_steps": 1,
                    "guidance_scale": 1.0,
                    "output_type": "latent",
                }
                try:
                    candidate(**kwargs)
                except TypeError:
                    # Pipeline may not accept output_type; skip full image path.
                    return WarmupResult(
                        attempted=True,
                        succeeded=False,
                        skipped_reason="latent_unsupported",
                        width=width,
                        height=height,
                        elapsed_ms=(time.perf_counter() - t0) * 1000.0,
                    )
                _sync_cuda(self._torch)
                elapsed = (time.perf_counter() - t0) * 1000.0
                LOGGER.info(
                    "warmup_ms=%.1f warmup_ok=true width=%s height=%s",
                    elapsed,
                    width,
                    height,
                )
                return WarmupResult(
                    attempted=True,
                    succeeded=True,
                    width=width,
                    height=height,
                    elapsed_ms=elapsed,
                )
            except Exception as exc:  # noqa: BLE001
                kind = type(exc).__name__
                last_err = f"{kind}"
                if "out of memory" in str(exc).lower() or kind in {
                    "OutOfMemoryError",
                    "CUDAOutOfMemoryError",
                    "HipOutOfMemoryError",
                }:
                    LOGGER.warning(
                        "warmup OOM at %sx%s: %s", width, height, kind
                    )
                else:
                    LOGGER.warning(
                        "warmup incompatible at %sx%s: %s", width, height, kind
                    )
        elapsed = (time.perf_counter() - t0) * 1000.0
        LOGGER.warning(
            "warmup_ms=%.1f warmup_ok=false warmup_skipped_reason=%s",
            elapsed,
            last_err or "warmup_failed",
        )
        return WarmupResult(
            attempted=True,
            succeeded=False,
            skipped_reason=last_err or "warmup_failed",
            elapsed_ms=elapsed,
        )

    # --- LoRA ---------------------------------------------------------

    def load_lora(self, lora_path: Path | str, *, adapter_name: str | None = None) -> None:
        path = Path(lora_path)
        if not path.is_file():
            raise FileNotFoundError(f"lora not found: {path}")

        name = adapter_name or self._adapter_name
        resolved = path.resolve()

        if self._pipe is None:
            # Legacy/unit-test path; Runtime attaches before LoRA in product flow.
            self.ensure_pipeline()
        assert self._pipe is not None
        gen = self._attached_generation

        if self._lora_loaded:
            if (
                self._lora_path is not None
                and self._lora_path.resolve() == resolved
                and self._lora_bound_generation == gen
            ):
                return  # same file on same attached generation → no-op
            raise RuntimeError(
                "a LoRA is already loaded; call unload_lora() before switching files "
                f"(current={self._lora_path}, requested={path})"
            )

        self._adapter_name = name
        t0 = time.perf_counter()
        self._pipe.load_lora_weights(
            str(path.parent),
            weight_name=path.name,
            adapter_name=name,
            local_files_only=True,
        )
        LOGGER.info("lora_load_ms=%.1f", (time.perf_counter() - t0) * 1000.0)
        self._lora_path = resolved
        self._lora_loaded = True
        self._lora_enabled = True
        self._lora_weight = DEFAULT_LORA_WEIGHT
        self._lora_bound_generation = gen
        self._apply_adapter_weight(self._lora_weight)

    def set_lora_weight(self, weight: float) -> None:
        if not self._lora_loaded:
            raise RuntimeError("set_lora_weight requires a loaded LoRA; call load_lora first")
        if self._pipe is None:
            raise RuntimeError("set_lora_weight requires an attached pipeline")
        value = resolve_lora_weight(weight)
        self._apply_adapter_weight(value)
        self._lora_weight = value
        self._lora_enabled = True

    def disable_lora(self) -> None:
        """Disable adapter effect without unloading weights."""
        if not self._lora_loaded:
            return
        if self._pipe is None:
            return
        disable = getattr(self._pipe, "disable_lora", None)
        if callable(disable):
            disable()
        else:
            self._apply_adapter_weight(0.0)
        self._lora_enabled = False

    def unload_lora(self) -> None:
        """Remove LoRA weights from the attached pipeline. Safe no-op if nothing loaded."""
        if not self._lora_loaded:
            return
        if self._pipe is not None:
            unload = getattr(self._pipe, "unload_lora_weights", None)
            if callable(unload):
                unload()
        self._reset_lora_fields()

    # --- generate -----------------------------------------------------

    def generate_with_attached_pipeline(
        self, request: DiffusersGenerateRequest
    ) -> Image.Image:
        """Formal inference; pipeline must already be attached."""
        if self._pipe is None or self._torch is None or self._device is None:
            raise RuntimeError("generate requires an attached pipeline")

        weight = resolve_lora_weight(request.lora_weight)

        if self._lora_loaded and self._lora_enabled:
            self._apply_adapter_weight(weight)
            self._lora_weight = weight
        elif self._lora_loaded and not self._lora_enabled:
            self.disable_lora()

        generator = self._torch.Generator(device=self._device).manual_seed(int(request.seed))
        t0 = time.perf_counter()
        result = self._pipe(
            prompt=request.prompt,
            negative_prompt=request.negative_prompt,
            width=int(request.width),
            height=int(request.height),
            num_inference_steps=int(request.steps),
            guidance_scale=float(request.guidance_scale),
            generator=generator,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._formal_inference_count += 1
        device_type = self._device_str.split(":", 1)[0]
        if self._formal_inference_count == 1:
            LOGGER.info(
                "first_inference_ms=%.1f pipeline_reused=false "
                "pipeline_generation=%s identity=%s device_type=%s",
                elapsed_ms,
                self._attached_generation,
                self._attached_identity,
                device_type,
            )
        else:
            LOGGER.info(
                "subsequent_inference_ms=%.1f pipeline_reused=true "
                "formal_n=%s pipeline_generation=%s identity=%s device_type=%s",
                elapsed_ms,
                self._formal_inference_count,
                self._attached_generation,
                self._attached_identity,
                device_type,
            )
        return result.images[0]

    def generate(self, request: DiffusersGenerateRequest) -> Image.Image:
        """Compatibility path: ensure attached then formal generate."""
        self.ensure_pipeline()
        return self.generate_with_attached_pipeline(request)

    def release(self) -> dict[str, int | str]:
        """Detach + dispose attached pipe and clear session torch bindings."""
        torch = self._torch
        before_alloc: int | str = "unsupported"
        before_reserved: int | str = "unsupported"
        if torch is not None:
            before_alloc = _mem_allocated(torch)
            before_reserved = _mem_reserved(torch)

        pipe = self.detach_pipeline()
        self.dispose_pipeline(pipe)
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

        self._torch = None

        return {
            "memory_allocated_before_release": before_alloc,
            "memory_reserved_before_release": before_reserved,
            "memory_allocated_after_release": after_alloc,
            "memory_reserved_after_release": after_reserved,
        }

    def update_paths(self, paths: DiffusersPaths) -> None:
        """Replace path config used by future ``build_pipeline`` calls."""
        self._paths = DiffusersPaths(
            checkpoint=Path(paths.checkpoint),
            config_dir=Path(paths.config_dir),
        )

    # --- internals ----------------------------------------------------

    def _reset_lora_fields(self) -> None:
        self._lora_path = None
        self._lora_loaded = False
        self._lora_enabled = False
        self._lora_weight = DEFAULT_LORA_WEIGHT
        self._lora_bound_generation = None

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


def _default_build_pipeline(
    torch: Any,
    checkpoint: Path,
    config_dir: Path,
    dtype: Any,
    device: Any,
) -> Any:
    """Pure builder: returns a local pipe; never writes session state."""
    from diffusers import StableDiffusionXLPipeline

    t_move = time.perf_counter()
    pipe = StableDiffusionXLPipeline.from_single_file(
        str(checkpoint),
        config=str(config_dir),
        torch_dtype=dtype,
        local_files_only=True,
        use_safetensors=True,
    )
    moved = pipe.to(device)
    LOGGER.info(
        "pipeline_to_device_ms=%.1f",
        (time.perf_counter() - t_move) * 1000.0,
    )
    return moved


# Back-compat alias for external imports / older call sites.
_default_load_pipeline = _default_build_pipeline


def _warmup_sizes(pipe: Any) -> tuple[tuple[int, int], ...]:
    scale = int(getattr(pipe, "vae_scale_factor", 8) or 8)
    if scale < 1:
        scale = 8
    unet = getattr(pipe, "unet", None)
    config = getattr(unet, "config", None) if unet is not None else None
    sample = int(getattr(config, "sample_size", 128) or 128)
    # Two pre-determined compatible sizes: sample*scale and a smaller multiple.
    primary = max(scale, sample * scale)
    # Cap below typical formal default (1024).
    primary = min(primary, 1024)
    primary = (primary // scale) * scale
    if primary < scale * 8:
        primary = scale * 8
    secondary = scale * 8  # e.g. 64 for scale=8
    if secondary == primary:
        return ((primary, primary),)
    # Prefer smaller first to keep warmup cheap.
    a, b = sorted({secondary, primary})
    return ((a, a), (b, b))


def _sync_cuda(torch: Any | None) -> None:
    if torch is None:
        return
    try:
        if hasattr(torch, "cuda") and callable(getattr(torch.cuda, "is_available", None)):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        elif hasattr(torch, "cuda") and hasattr(torch.cuda, "synchronize"):
            torch.cuda.synchronize()
    except Exception:  # noqa: BLE001
        pass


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
