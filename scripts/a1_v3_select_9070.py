#!/usr/bin/env python3
"""A1-V3: enumerate devices; select AMD Radeon RX 9070 XT by exact name."""

from __future__ import annotations

import json

TARGET = "AMD Radeon RX 9070 XT"
MIN_GIB = 14.0
MAX_GIB = 18.0


def main() -> int:
    import sys

    print("A1V3_0_START", flush=True)
    print(f"sys.executable={sys.executable}", flush=True)
    print(f"sys.prefix={sys.prefix}", flush=True)
    print("A1V3_1_BEFORE_IMPORT", flush=True)
    import torch  # noqa: WPS433

    print("A1V3_2_AFTER_IMPORT", flush=True)
    print(f"torch.__file__={torch.__file__}", flush=True)
    print("A1V3_3_BEFORE_ENUM", flush=True)
    n = int(torch.cuda.device_count())
    devices = []
    for i in range(n):
        name = torch.cuda.get_device_name(i)
        total = int(torch.cuda.get_device_properties(i).total_memory)
        devices.append(
            {
                "index": i,
                "name": name,
                "total_memory": total,
                "total_memory_gib": round(total / (1024**3), 3),
            }
        )
        print(
            f"visible[{i}] name={name!r} total_memory={total} "
            f"gib={total / (1024**3):.3f}",
            flush=True,
        )

    matches = [d for d in devices if d["name"] == TARGET]
    if len(matches) != 1:
        print(f"A1V3_FAIL matches={len(matches)} visible={devices}", flush=True)
        print("A1V3_DONE_FAIL", flush=True)
        return 3

    sel = matches[0]
    gib = sel["total_memory"] / (1024**3)
    if not (MIN_GIB <= gib <= MAX_GIB):
        print(f"A1V3_FAIL vram gib={gib}", flush=True)
        print("A1V3_DONE_FAIL", flush=True)
        return 4

    out = {
        "selected_device_index": sel["index"],
        "selected_device_name": sel["name"],
        "selected_device_total_memory": sel["total_memory"],
        "selected_device_total_memory_gib": round(gib, 3),
        "visible_devices": devices,
    }
    print("A1V3_SELECT_JSON=" + json.dumps(out, ensure_ascii=False), flush=True)
    print("A1V3_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
