#!/usr/bin/env python3
"""Import-only module probe for M2.2 ROCm DLL diagnostics.

STRICT: import torch only. Never call torch.cuda.* or any HIP device init API.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any


RELATED_KEYWORDS = (
    "torch_hip",
    "c10_hip",
    "amdhip",
    "amd_comgr",
    "hipblas",
    "hipspars",
    "hipfft",
    "hiprand",
    "rocblas",
    "rocm",
    "hsa-",
    "hsa_",
    "miopen",
    "rccl",
)


def related_path(path: str) -> bool:
    low = path.lower().replace("/", "\\")
    return any(k in low for k in RELATED_KEYWORDS)


def collect_via_psutil() -> tuple[list[str], str]:
    try:
        import psutil  # type: ignore
    except Exception as exc:  # noqa: BLE001
        return [], f"psutil_unavailable:{type(exc).__name__}:{exc}"

    try:
        proc = psutil.Process()
        paths: list[str] = []
        for m in proc.memory_maps(grouped=False):
            path = getattr(m, "path", None) or ""
            if path and related_path(path):
                paths.append(path)
        return sorted(set(paths)), "psutil.memory_maps"
    except Exception as exc:  # noqa: BLE001
        return [], f"psutil_memory_maps_failed:{type(exc).__name__}:{exc}"


def main() -> int:
    # --sleep retained for manual debugging only; diagnostic host must not use it.
    parser = argparse.ArgumentParser()
    parser.add_argument("--sleep", type=float, default=0.0)
    args = parser.parse_args()

    payload: dict[str, Any] = {
        "ok": False,
        "torch_version": None,
        "torch_version_hip": None,
        "torch_file": None,
        "pid": None,
        "loaded_modules_method": None,
        "loaded_related_modules": [],
        "notes": [
            "import-only probe; torch.cuda.* intentionally not called",
            "modules loaded only at HIP device init will NOT appear here",
        ],
        "error": None,
    }
    try:
        payload["pid"] = int(__import__("os").getpid())
        print(f"IMPORT_ONLY_PID={payload['pid']}", file=sys.stderr, flush=True)

        import torch  # noqa: WPS433

        payload["torch_version"] = getattr(torch, "__version__", None)
        payload["torch_version_hip"] = getattr(getattr(torch, "version", None), "hip", None)
        payload["torch_file"] = getattr(torch, "__file__", None)

        mods, method = collect_via_psutil()
        payload["loaded_modules_method"] = method
        payload["loaded_related_modules"] = mods
        if method.startswith("psutil_unavailable") or method.startswith(
            "psutil_memory_maps_failed"
        ):
            payload["notes"].append(
                "psutil unavailable or failed; PowerShell host may use Get-Process.Modules"
            )
            payload["psutil_status"] = method

        if args.sleep and args.sleep > 0:
            time.sleep(float(args.sleep))

        payload["ok"] = True
        print(json.dumps(payload, ensure_ascii=False))
        return 0
    except Exception as exc:  # noqa: BLE001
        payload["error"] = f"{type(exc).__name__}: {exc}"
        print(json.dumps(payload, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
