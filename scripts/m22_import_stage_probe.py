#!/usr/bin/env python3
"""Minimal staged import probe. No cuda, no psutil, no sleep, no module enum."""

from __future__ import annotations


def _print_interpreter() -> None:
    import sys

    print(f"sys.executable={sys.executable}", flush=True)
    print(
        f"sys._base_executable={getattr(sys, '_base_executable', None)}",
        flush=True,
    )
    print(f"sys.prefix={sys.prefix}", flush=True)
    print(f"sys.base_prefix={sys.base_prefix}", flush=True)


def main() -> int:
    print("STAGE_0_START", flush=True)
    _print_interpreter()
    print("STAGE_1_BEFORE_IMPORT", flush=True)
    import torch  # noqa: WPS433

    print("STAGE_2_AFTER_IMPORT", flush=True)
    print(f"torch.__version__={getattr(torch, '__version__', None)}", flush=True)
    print(
        f"torch.version.hip={getattr(getattr(torch, 'version', None), 'hip', None)}",
        flush=True,
    )
    print(f"torch.__file__={getattr(torch, '__file__', None)}", flush=True)
    print("STAGE_3_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
