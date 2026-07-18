#!/usr/bin/env python3
"""M2.1a: download exactly 14 small SDXL config/tokenizer files (whitelist only)."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import hf_hub_download
from huggingface_hub.utils import EntryNotFoundError

REPO_ID = "stabilityai/stable-diffusion-xl-base-1.0"
REVISION = "462165984030d82259a11f4367a4eed129e94a7b"
OUT_DIR = Path(r"D:\app\models\diffusers-configs\stable-diffusion-xl-base-1.0@46216598")

# Exact whitelist only (A+B). No allow_patterns expansion.
WHITELIST: dict[str, int] = {
    "model_index.json": 609,
    "scheduler/scheduler_config.json": 479,
    "text_encoder/config.json": 565,
    "text_encoder_2/config.json": 575,
    "unet/config.json": 1680,
    "vae/config.json": 642,
    "tokenizer/merges.txt": 524619,
    "tokenizer/special_tokens_map.json": 472,
    "tokenizer/tokenizer_config.json": 737,
    "tokenizer/vocab.json": 1059962,
    "tokenizer_2/merges.txt": 524619,
    "tokenizer_2/special_tokens_map.json": 460,
    "tokenizer_2/tokenizer_config.json": 725,
    "tokenizer_2/vocab.json": 1059962,
}

FORBIDDEN_SUFFIXES = (
    ".safetensors",
    ".bin",
    ".onnx",
    ".msgpack",
    ".pt",
    ".pth",
    ".ckpt",
    ".h5",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_rel_allowed(rel: str) -> None:
    if rel not in WHITELIST:
        raise RuntimeError(f"STOP: path not on whitelist: {rel}")
    lower = rel.lower()
    if any(lower.endswith(sfx) for sfx in FORBIDDEN_SUFFIXES):
        raise RuntimeError(f"STOP: suspected weight suffix: {rel}")
    if any(tok in lower for tok in ("diffusion_pytorch_model", "flax_model", "openvino_model")):
        raise RuntimeError(f"STOP: suspected weight path: {rel}")


def main() -> int:
    if len(WHITELIST) != 14:
        raise RuntimeError(f"Whitelist must be exactly 14, got {len(WHITELIST)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    downloaded_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    for rel, expected_size in WHITELIST.items():
        assert_rel_allowed(rel)
        print(f"[M2.1a] downloading {rel} (expected {expected_size} bytes)", flush=True)
        try:
            cached = hf_hub_download(
                repo_id=REPO_ID,
                filename=rel,
                revision=REVISION,
                force_download=False,
            )
        except EntryNotFoundError as exc:
            raise RuntimeError(f"STOP: file not found on Hub: {rel}") from exc

        src = Path(cached)
        if not src.is_file():
            raise RuntimeError(f"STOP: download did not produce file: {rel}")

        actual = src.stat().st_size
        if expected_size and actual != expected_size:
            # Soft check first: stop on large deviation suggesting wrong asset.
            if abs(actual - expected_size) > max(64, expected_size // 100):
                raise RuntimeError(
                    f"STOP: size mismatch for {rel}: expected {expected_size}, got {actual}"
                )
            print(
                f"[M2.1a] WARN size differs slightly for {rel}: "
                f"expected {expected_size}, got {actual}",
                flush=True,
            )

        dest = OUT_DIR / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = src.read_bytes()
        if len(data) != actual:
            raise RuntimeError(f"STOP: read size mismatch for {rel}")
        dest.write_bytes(data)

        # Post-write checks
        assert_rel_allowed(rel)
        written = dest.stat().st_size
        if written != actual:
            raise RuntimeError(f"STOP: written size mismatch for {rel}")
        digest = sha256_file(dest)
        entries.append(
            {
                "relative_path": rel,
                "bytes": written,
                "sha256": digest,
                "expected_bytes": expected_size,
            }
        )
        print(f"[M2.1a] ok {rel} bytes={written} sha256={digest[:16]}...", flush=True)

    # Directory must contain exactly these 14 files (no extras).
    on_disk: list[str] = []
    for path in sorted(OUT_DIR.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            rel = path.relative_to(OUT_DIR).as_posix()
            on_disk.append(rel)
            assert_rel_allowed(rel)
            if any(rel.lower().endswith(sfx) for sfx in FORBIDDEN_SUFFIXES):
                raise RuntimeError(f"STOP: forbidden suffix on disk: {rel}")

    if sorted(on_disk) != sorted(WHITELIST.keys()):
        raise RuntimeError(
            "STOP: on-disk set != whitelist.\n"
            f"on_disk={sorted(on_disk)}\n"
            f"whitelist={sorted(WHITELIST.keys())}"
        )

    total_bytes = sum(e["bytes"] for e in entries)
    manifest = {
        "milestone": "M2.1a",
        "repo_id": REPO_ID,
        "revision": REVISION,
        "target_dir": str(OUT_DIR),
        "downloaded_at": downloaded_at,
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "exactly_14_files": len(entries) == 14,
        "no_weight_suffixes": True,
        "base_weights_source": (
            r"D:\app\models\animagine-xl-4.0\animagine-xl-4.0.safetensors"
            r"\animagine-xl-4.0.safetensors"
        ),
        "lora_not_used_in_m21": (
            r"E:\dorotool\data\doro\train\m4_v1_training_runs"
            r"\v1_20260716_r1_frozen_retry2\animagine_xl4_rank16_1500"
            r"\doro_m4_v1_rank16_step1500.safetensors"
        ),
        "files": entries,
        "assertions": {
            "file_count_is_14": len(entries) == 14,
            "no_safetensors_bin_onnx_msgpack": all(
                not e["relative_path"].lower().endswith(FORBIDDEN_SUFFIXES)
                for e in entries
            ),
            "no_file_over_10mb": all(e["bytes"] < 10 * 1024 * 1024 for e in entries),
        },
    }
    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[M2.1a] wrote {manifest_path}")
    print(f"[M2.1a] file_count={len(entries)} total_bytes={total_bytes}")
    if len(entries) != 14:
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"[M2.1a] FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1)
