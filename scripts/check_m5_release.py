"""Read-only source/Git release checks; never downloads, copies, or deletes assets."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from dorofill.model_manager.catalog import ModelCatalog
from dorofill.model_manager.checksum import sha256_file
from dorofill.registry import CharacterRegistry

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_SUFFIXES = {
    ".safetensors", ".ckpt", ".pt", ".lora", ".npz", ".zip",
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".log",
}
MAX_TRACKED_BYTES = 10 * 1024 * 1024


def tracked_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True
    )
    return [Path(p.decode("utf-8")) for p in result.stdout.split(b"\0") if p]


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only M5/M6 release boundary check")
    parser.add_argument("--lora", type=Path, help="Optional local Doro V1 LoRA to verify")
    args = parser.parse_args()

    failures: list[str] = []
    forbidden = [str(p) for p in tracked_files() if p.suffix.lower() in FORBIDDEN_SUFFIXES]
    if forbidden:
        failures.append("forbidden tracked files: " + ", ".join(forbidden))
    large = [str(p) for p in tracked_files() if (ROOT / p).is_file() and (ROOT / p).stat().st_size > MAX_TRACKED_BYTES]
    if large:
        failures.append("unexpected tracked files over 10 MiB: " + ", ".join(large))

    registry = CharacterRegistry()
    discovered = registry.load(ROOT / "characters")
    failures.extend(str(error) for error in discovered.errors)
    doro = registry.get("doro")
    if (
        doro.distribution.status != "public_noncommercial_distribution"
        or not doro.distribution.license_cleared
        or doro.distribution.remote_asset_url is not None
    ):
        failures.append(
            "M6 Doro boundary must be public_noncommercial_distribution/"
            "license_cleared=true with no remote automatic-download URL"
        )

    catalog = ModelCatalog.load(ROOT / "config" / "model_catalog.json")
    lora_asset = catalog.get("doro-lora-v1")
    if lora_asset is None or lora_asset.is_download_ready():
        failures.append("Doro LoRA must exist as a verified manual asset, not one-click downloadable")

    verified_lora = None
    if args.lora is not None:
        path = args.lora.resolve()
        if not path.is_file():
            failures.append(f"LoRA missing: {path}")
        else:
            actual_size = path.stat().st_size
            actual_sha = sha256_file(path)
            verified_lora = {"path": str(path), "size_bytes": actual_size, "sha256": actual_sha}
            if actual_size != doro.model.lora_size_bytes:
                failures.append(f"LoRA size mismatch: {actual_size}")
            if actual_sha != doro.model.lora_sha256:
                failures.append(f"LoRA SHA-256 mismatch: {actual_sha}")

    report = {
        "status": "pass" if not failures else "fail",
        "tracked_files": len(tracked_files()),
        "forbidden_tracked_files": forbidden,
        "large_tracked_files": large,
        "doro_distribution": doro.distribution.model_dump(),
        "doro_lora_downloadable": bool(lora_asset and lora_asset.is_download_ready()),
        "verified_lora": verified_lora,
        "failures": failures,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
