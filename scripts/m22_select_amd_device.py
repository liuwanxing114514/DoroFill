#!/usr/bin/env python3
"""Select AMD Radeon RX 9070 XT by exact name. No silent cuda:0 / CPU / iGPU fallback."""

from __future__ import annotations

import json
import sys
from typing import Any


TARGET_NAME = "AMD Radeon RX 9070 XT"
# Accept ~16GB cards with small reporting variance.
MIN_GIB = 14.0
MAX_GIB = 18.0
IGPU_NAME_MARKERS = (
    "AMD Radeon(TM) Graphics",
    "AMD Radeon Graphics",
)


def enumerate_cuda_devices(torch: Any) -> list[dict[str, Any]]:
    devices: list[dict[str, Any]] = []
    count = int(torch.cuda.device_count())
    for index in range(count):
        name = torch.cuda.get_device_name(index)
        props = torch.cuda.get_device_properties(index)
        total_memory = int(props.total_memory)
        devices.append(
            {
                "index": index,
                "name": name,
                "total_memory": total_memory,
                "total_memory_gib": round(total_memory / (1024**3), 3),
            }
        )
    return devices


def select_rx9070_xt(torch: Any) -> dict[str, Any]:
    """Return selection dict or raise RuntimeError with STOP reason."""
    if not torch.cuda.is_available():
        raise RuntimeError("STOP: torch.cuda.is_available() is False; refusing CPU fallback")

    devices = enumerate_cuda_devices(torch)
    matches = [d for d in devices if d["name"] == TARGET_NAME]

    if not matches:
        raise RuntimeError(
            "STOP: target device not found by exact name "
            f"{TARGET_NAME!r}. visible={devices}"
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"STOP: multiple devices named {TARGET_NAME!r}: {matches}"
        )

    selected = matches[0]
    if selected["name"] in IGPU_NAME_MARKERS or (
        "Graphics" in selected["name"] and "9070" not in selected["name"]
    ):
        raise RuntimeError(f"STOP: refused iGPU selection: {selected}")

    gib = selected["total_memory"] / (1024**3)
    if not (MIN_GIB <= gib <= MAX_GIB):
        raise RuntimeError(
            f"STOP: selected device VRAM {gib:.2f} GiB not in "
            f"[{MIN_GIB}, {MAX_GIB}] for ~16GB check: {selected}"
        )

    index = int(selected["index"])
    torch.cuda.set_device(index)
    return {
        "selected_device_index": index,
        "selected_device_name": selected["name"],
        "selected_device_total_memory": selected["total_memory"],
        "selected_device_total_memory_gib": round(gib, 3),
        "visible_devices": devices,
        "torch_device": f"cuda:{index}",
    }


def main() -> int:
    """CLI probe used before M2.2 GPU work."""
    import torch

    try:
        selection = select_rx9070_xt(torch)
    except Exception as exc:
        payload = {"ok": False, "error": str(exc)}
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        print(str(exc), file=sys.stderr)
        return 2

    # Light compute sanity on the selected index only.
    device = selection["torch_device"]
    x = torch.randn(64, 64, device=device, dtype=torch.bfloat16)
    torch.cuda.synchronize(selection["selected_device_index"])
    selection["ok"] = True
    selection["probe_mean"] = float(x.mean())
    print(json.dumps(selection, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
