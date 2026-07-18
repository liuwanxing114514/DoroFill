#!/usr/bin/env python3
"""R2b: only torch.cuda.device_count(). Run only after R2a passed."""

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
    print("R2B_0_START", flush=True)
    _print_interpreter()
    print("R2B_1_BEFORE_IMPORT", flush=True)
    import torch  # noqa: WPS433

    print("R2B_2_AFTER_IMPORT", flush=True)
    print(f"torch.__file__={torch.__file__}", flush=True)
    print("R2B_3_BEFORE_DEVICE_COUNT", flush=True)
    n = torch.cuda.device_count()
    print(f"torch.cuda.device_count={n}", flush=True)
    print("R2B_4_DONE", flush=True)
    return 0 if n >= 1 else 3


if __name__ == "__main__":
    raise SystemExit(main())
