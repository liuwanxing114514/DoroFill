from __future__ import annotations

import runpy
import sys
from pathlib import Path

import torch


# PyTorch ROCm on Windows can expose torch.distributed without this API. Accelerate
# calls it during teardown after a successful save; provide the correct no-process-
# group result so the final checkpoint is not skipped.
if hasattr(torch, "distributed") and not hasattr(torch.distributed, "is_initialized"):
    torch.distributed.is_initialized = lambda: False  # type: ignore[attr-defined]

if len(sys.argv) < 2:
    raise SystemExit("usage: run_sdxl_rocm.py ENTRYPOINT [ARGS...]")
entrypoint = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(entrypoint.parent))
sys.argv = [str(entrypoint), *sys.argv[2:]]
runpy.run_path(str(entrypoint), run_name="__main__")
