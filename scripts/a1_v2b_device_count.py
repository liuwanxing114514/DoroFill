#!/usr/bin/env python3
"""A1-V2b: only device_count()."""

from __future__ import annotations


def main() -> int:
    import sys

    print("A1V2B_0_START", flush=True)
    print(f"sys.executable={sys.executable}", flush=True)
    print(f"sys.prefix={sys.prefix}", flush=True)
    print("A1V2B_1_BEFORE_IMPORT", flush=True)
    import torch  # noqa: WPS433

    print("A1V2B_2_AFTER_IMPORT", flush=True)
    print("A1V2B_3_BEFORE_DEVICE_COUNT", flush=True)
    n = torch.cuda.device_count()
    print(f"torch.cuda.device_count={n}", flush=True)
    print("A1V2B_DONE", flush=True)
    return 0 if n >= 1 else 3


if __name__ == "__main__":
    raise SystemExit(main())
