#!/usr/bin/env python3
"""R2a: only torch.cuda.is_available(). Separate process from R2b."""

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
    print("R2A_0_START", flush=True)
    _print_interpreter()
    print("R2A_1_BEFORE_IMPORT", flush=True)
    import torch  # noqa: WPS433

    print("R2A_2_AFTER_IMPORT", flush=True)
    print(f"torch.__version__={torch.__version__}", flush=True)
    print(f"torch.version.hip={getattr(torch.version, 'hip', None)}", flush=True)
    print(f"torch.__file__={torch.__file__}", flush=True)
    print("R2A_3_BEFORE_IS_AVAILABLE", flush=True)
    avail = torch.cuda.is_available()
    print(f"torch.cuda.is_available={avail}", flush=True)
    print("R2A_4_DONE", flush=True)
    return 0 if avail else 3


if __name__ == "__main__":
    raise SystemExit(main())
