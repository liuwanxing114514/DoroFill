#!/usr/bin/env python3
"""A1-V1: import torch only."""

from __future__ import annotations


def main() -> int:
    import sys

    print("A1V1_0_START", flush=True)
    print(f"sys.executable={sys.executable}", flush=True)
    print(f"sys._base_executable={getattr(sys, '_base_executable', None)}", flush=True)
    print(f"sys.prefix={sys.prefix}", flush=True)
    print(f"sys.base_prefix={sys.base_prefix}", flush=True)
    print("A1V1_1_BEFORE_IMPORT", flush=True)
    import torch  # noqa: WPS433

    print("A1V1_2_AFTER_IMPORT", flush=True)
    print(f"torch.__version__={torch.__version__}", flush=True)
    print(f"torch.version.hip={getattr(torch.version, 'hip', None)}", flush=True)
    print(f"torch.__file__={torch.__file__}", flush=True)
    print("A1V1_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
