from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import uuid
from collections import Counter
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "data" / "doro" / "train" / "v1_20260715_r2_candidate_dedup6"
DEFAULT_OUTPUT = ROOT / "data" / "doro" / "train" / "v1_20260716_r1_frozen"
M1_PROMPTS = ROOT / "data" / "doro" / "train" / "m1_validation" / "prompts"
TRIGGER = "drx_doro"
EXPECTED_COUNTS = {"train": 72, "test": 18}
EXPECTED_CATEGORIES = {"action": 20, "emotion": 15, "scene": 12, "standard": 25}
DHASH_THRESHOLD = 18


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def dhash(path: Path, size: int = 16) -> int:
    with Image.open(path) as image:
        gray = image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
        pixels = list(gray.get_flattened_data()) if hasattr(gray, "get_flattened_data") else list(gray.getdata())
    value = 0
    for y in range(size):
        offset = y * (size + 1)
        for x in range(size):
            value = (value << 1) | int(pixels[offset + x] > pixels[offset + x + 1])
    return value


def audit(dataset: Path) -> tuple[list[dict[str, str]], dict[str, object]]:
    manifest_path = dataset / "records" / "manifest.csv"
    rows = load_csv(manifest_path)
    metadata = [json.loads(line) for line in (dataset / "records" / "metadata.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    failures: list[str] = []
    ids: set[str] = set()
    processed: dict[str, str] = {}
    perceptual: dict[str, int] = {}
    split_counts = Counter(row["split"] for row in rows)
    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]

    if len(rows) != 90 or dict(split_counts) != EXPECTED_COUNTS:
        failures.append(f"count mismatch: rows={len(rows)} splits={dict(split_counts)}")
    if Counter(row["primary_category"] for row in train) != Counter(EXPECTED_CATEGORIES):
        failures.append("training category counts changed")
    metadata_as_csv = [{key: str(value) for key, value in item.items()} for item in metadata]
    if metadata_as_csv != rows:
        failures.append("metadata.jsonl differs semantically from manifest.csv")
    if len({row["source_family_id"] for row in train} & {row["source_family_id"] for row in test}):
        failures.append("train/test source-family overlap")

    expected_images: set[str] = set()
    expected_captions: set[str] = set()
    for row in rows:
        row_id = row["dataset_id"]
        if row_id in ids:
            failures.append(f"duplicate dataset_id: {row_id}")
        ids.add(row_id)
        image_path = dataset / row["image"]
        caption_path = dataset / row["caption_file"]
        expected_images.add(image_path.resolve().as_posix().lower())
        expected_captions.add(caption_path.resolve().as_posix().lower())
        if not image_path.is_file() or not caption_path.is_file():
            failures.append(f"missing image/caption: {row_id}")
            continue
        actual_hash = sha256(image_path)
        if actual_hash != row["processed_sha256"]:
            failures.append(f"processed SHA-256 mismatch: {row_id}")
        if actual_hash in processed:
            failures.append(f"exact duplicate: {processed[actual_hash]} / {row_id}")
        processed[actual_hash] = row_id
        with Image.open(image_path) as image:
            image.verify()
        with Image.open(image_path) as image:
            width, height = image.size
        if (width, height) != (int(row["processed_width"]), int(row["processed_height"])):
            failures.append(f"dimension mismatch: {row_id}")
        if min(width, height) < 512:
            failures.append(f"short edge below 512: {row_id}")
        caption = caption_path.read_text(encoding="utf-8").strip()
        if caption != row["caption"] or not caption.startswith(TRIGGER + ", "):
            failures.append(f"caption mismatch/trigger violation: {row_id}")
        if any(ord(char) > 127 for char in caption):
            failures.append(f"caption is not controlled English/ASCII: {row_id}")
        if row["split"] == "train" and any(row[field] != "2" for field in ("identity_score", "quality_score", "caption_score")):
            failures.append(f"non-passing train score: {row_id}")
        source_path = ROOT / row["source"]
        if not source_path.is_file() or sha256(source_path) != row["source_sha256"]:
            failures.append(f"source SHA-256 mismatch/missing: {row_id}")
        perceptual[row_id] = dhash(image_path)

    actual_images = {path.resolve().as_posix().lower() for path in (dataset / "images").rglob("*.png")}
    actual_captions = {path.resolve().as_posix().lower() for path in (dataset / "images").rglob("*.txt")}
    if actual_images != expected_images or actual_captions != expected_captions:
        failures.append("manifest/image/caption file set is not bijective")

    near_pairs: list[dict[str, object]] = []
    for index, left in enumerate(rows):
        for right in rows[index + 1 :]:
            distance = (perceptual[left["dataset_id"]] ^ perceptual[right["dataset_id"]]).bit_count()
            if distance <= DHASH_THRESHOLD:
                near_pairs.append({"left": left["dataset_id"], "right": right["dataset_id"], "distance": distance})
    if near_pairs:
        failures.append(f"perceptual near duplicates: {near_pairs}")

    report: dict[str, object] = {
        "dataset_version": dataset.name,
        "manifest_rows": len(rows),
        "train_rows": len(train),
        "test_rows": len(test),
        "category_counts": dict(sorted(Counter(row["primary_category"] for row in train).items())),
        "processed_sha256_verified": len(processed),
        "source_sha256_verified": sum((ROOT / row["source"]).is_file() for row in rows),
        "caption_trigger_compliance": f"{len(rows) - sum('caption' in item for item in failures)}/{len(rows)}",
        "minimum_short_edge": min(min(int(row["processed_width"]), int(row["processed_height"])) for row in rows),
        "exact_duplicate_pairs": [],
        "dhash256_threshold": DHASH_THRESHOLD,
        "near_duplicate_pairs": near_pairs,
        "source_family_overlap_train_test": sorted({row["source_family_id"] for row in train} & {row["source_family_id"] for row in test}),
        "failures": failures,
        "passed": not failures,
    }
    return rows, report


def write_dataset_toml(path: Path) -> None:
    lines = [
        "[general]", "resolution = 1024", 'caption_extension = \".txt\"', "shuffle_caption = true",
        "keep_tokens = 1", "enable_bucket = true", "bucket_no_upscale = false",
        "min_bucket_reso = 256", "max_bucket_reso = 2048", "", "[[datasets]]", "batch_size = 1",
    ]
    for category in ("standard", "emotion", "action", "scene"):
        lines += ["", "  [[datasets.subsets]]", f'  image_dir = \"images/train/{category}\"', "  num_repeats = 1"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_hash_inventory(root: Path) -> tuple[int, str]:
    target = root / "records" / "FILE_SHA256.csv"
    files = sorted(path for path in root.rglob("*") if path.is_file() and path != target)
    rows = [(path.relative_to(root).as_posix(), path.stat().st_size, sha256(path)) for path in files]
    with target.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "bytes", "sha256"])
        writer.writerows(rows)
    digest = hashlib.sha256()
    for relative, size, file_hash in rows:
        digest.update(f"{relative}\0{size}\0{file_hash}\n".encode("utf-8"))
    return len(rows), digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit and safely freeze the approved Doro M4 V1 dataset.")
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    rows, audit_report = audit(source)
    print(json.dumps(audit_report, ensure_ascii=False, indent=2))
    if not audit_report["passed"]:
        return 2
    if args.audit_only:
        return 0
    if output.exists():
        raise FileExistsError(f"refusing to overwrite frozen dataset: {output}")

    staging = output.with_name(f".{output.name}.staging-{uuid.uuid4().hex[:8]}")
    if staging.exists():
        raise FileExistsError(staging)
    try:
        shutil.copytree(source, staging, copy_function=shutil.copy2)
        summary_path = staging / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary.update({"dataset_version": output.name, "state": "frozen", "candidate_frozen": True,
                        "frozen_from": source.name, "frozen_at": "2026-07-16 Asia/Shanghai"})
        summary.pop("gap_to_100", None)
        summary.pop("gap_to_140", None)
        summary.pop("category_gaps_to_100_target", None)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        prompts = staging / "prompts"
        prompts.mkdir()
        for name in ("benchmark_prompts.json", "BENCHMARK_PROMPTS.md", "benchmark_prompts_sdxl_gen.txt"):
            shutil.copy2(M1_PROMPTS / name, prompts / name)
        write_dataset_toml(staging / "dataset.toml")
        matrix = {
            "dataset_version": output.name, "trigger": TRIGGER, "seed": 20260714,
            "base_model": "cagliostrolab/animagine-xl-4.0", "base_model_revision": "2b7c1b397761bf5bd3cc42e5b39ec99314a75a96",
            "base_model_file": "D:/app/models/animagine-xl-4.0/animagine-xl-4.0.safetensors/animagine-xl-4.0.safetensors",
            "rank": 16, "alpha": 16, "scope": "U-Net-only", "resolution": 1024, "bucket": True,
            "batch_size": 1, "gradient_accumulation_steps": 4, "precision": "fp16", "unet_lr": 0.0001,
            "optimizer": "AdamW", "attention": "sdpa", "save_every_n_steps": 200,
            "runs": [1000, 1500, 2000], "inference": {"lora_weight": 0.85, "width": 1024, "height": 1024, "sampler": "Euler a", "steps": 28, "cfg": 6.5},
        }
        (staging / "training_matrix.json").write_text(json.dumps(matrix, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        frozen_audit = dict(audit_report)
        frozen_audit.update({"dataset_version": output.name, "state": "frozen", "frozen_from": source.name})
        (staging / "records" / "FREEZE_AUDIT.json").write_text(json.dumps(frozen_audit, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (staging / "records" / "REPRODUCIBILITY.md").write_text(
            "# Doro LoRA V1 frozen reproducibility record\n\n"
            f"- Dataset: `{output.name}` (safe copy of `{source.name}`)\n"
            "- Split: 72 train / 18 isolated test; no reselection.\n"
            "- Trigger: `drx_doro`; training seed: `20260714`.\n"
            "- Base: Animagine XL 4.0 revision `2b7c1b397761bf5bd3cc42e5b39ec99314a75a96`.\n"
            "- Training: rank/alpha 16/16, U-Net-only, 1024 buckets, FP16, AdamW, LR 1e-4, batch 1, grad accumulation 4, SDPA.\n"
            "- Matrix: 1000 / 1500 / 2000 steps; save every 200 steps; identical data, prompt set and seeds.\n"
            "- Inference: LoRA 0.85, 1024x1024, Euler a, 28 steps, CFG 6.5.\n"
            "- Rights state remains `internal_eval_only` / `license_cleared=false`; this freeze does not assert public-release permission.\n",
            encoding="utf-8",
        )
        file_count, root_hash = write_hash_inventory(staging)
        (staging / "FROZEN_REPORT.md").write_text(
            "# Doro LoRA V1 frozen dataset\n\n"
            "状态：`frozen`。不得原地改写；任何变化必须建立新版本目录。\n\n"
            "- 训练图：72；独立测试图：18。\n- 类别：standard 25 / emotion 15 / action 20 / scene 12。\n"
            "- Manifest、处理图 SHA-256、源图 SHA-256、caption、尺寸均已逐项复核。\n"
            "- 精确重复 0；dHash-256 距离 <=18 的感知近重复 0；训练/测试来源家族重叠 0。\n"
            "- Caption 与唯一触发词 `drx_doro` 合规 90/90；训练评分完整 72/72。\n"
            f"- SHA-256 清单覆盖 {file_count} 个文件；清单根摘要 `{root_hash}`。\n"
            "- 许可边界仍为 internal evaluation only，冻结不改变权利状态。\n",
            encoding="utf-8",
        )
        staging.rename(output)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    print(json.dumps({"created": str(output), "rows": len(rows)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
