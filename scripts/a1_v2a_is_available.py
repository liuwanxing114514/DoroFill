#!/usr/bin/env python3
"""A1-V2a: only is_available()."""

from __future__ import annotations


def main() -> int:
    import sys

    print("A1V2A_0_START", flush=True)
    print(f"sys.executable={sys.executable}", flush=True)
    print(f"sys.prefix={sys.prefix}", flush=True)
    print("A1V2A_1_BEFORE_IMPORT", flush=True)
    import torch  # noqa: WPS433

    print("A1V2A_2_AFTER_IMPORT", flush=True)
    print(f"torch.__file__={torch.__file__}", flush=True)
    print("A1V2A_3_BEFORE_IS_AVAILABLE", flush=True)
    avail = torch.cuda.is_available()
    print(f"torch.cuda.is_available={avail}", flush=True)
    print("A1V2A_DONE", flush=True)
    return 0 if avail else 3


if __name__ == "__main__":
    raise SystemExit(main())
