"""Audit a staged Windows release and emit a machine-readable inventory."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ALLOWED_LORA = "doro_m4_v1_rank16_step1500.safetensors"
ALLOWED_LORA_SHA = "d7366dabecc111aff074e44d264d326f9e0b5f3a79198ee93e1399d54e40c1c0"
FORBIDDEN_SUFFIXES = {".ckpt", ".pt", ".pth", ".npz", ".latent", ".log"}
FORBIDDEN_MEDIA = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4"}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / "DoroFill.exe").is_file():
        raise SystemExit("DoroFill.exe missing")
    errors: list[str] = []
    inventory = []
    loras = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        size = path.stat().st_size
        sha = digest(path)
        inventory.append({"path": rel, "size": size, "sha256": sha})
        suffix = path.suffix.lower()
        if suffix == ".safetensors":
            loras.append(rel)
            if path.name != ALLOWED_LORA or sha != ALLOWED_LORA_SHA or size != 85_439_124:
                errors.append(f"unapproved model weight: {rel}")
        is_runtime = rel.startswith("_internal/")
        is_branding = rel.startswith("resources/branding/") and suffix in {".png", ".ico"}
        if suffix in FORBIDDEN_SUFFIXES or (
            suffix in FORBIDDEN_MEDIA and not is_runtime and not is_branding
        ):
            errors.append(f"forbidden release content: {rel}")
        lower = rel.lower()
        if Path(rel).name.lower() in {"sd-cli.exe", "sd.exe"} or "stable-diffusion.cpp" in lower:
            errors.append(f"forbidden Vulkan runtime binary/source: {rel}")
        if not is_runtime and any(part in lower for part in ("training", "test_images", "evaluation", "dataset", "raw_logs")):
            errors.append(f"forbidden content name: {rel}")
    expected_lora = f"models/loras/{ALLOWED_LORA}"
    if loras != [expected_lora]:
        errors.append(f"expected only {expected_lora}, got {loras}")
    report = {"root": str(root), "ok": not errors, "errors": errors, "files": inventory}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if errors:
        for error in errors:
            print(error)
        return 1
    print(f"release audit passed: {len(inventory)} files; only approved Doro LoRA included")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
