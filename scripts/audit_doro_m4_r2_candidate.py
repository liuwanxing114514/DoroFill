from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "data" / "doro" / "train" / "v1_20260715_r2_candidate"


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit the materialized Doro M4 R2 candidate without changing images.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--write-report", action="store_true")
    args = parser.parse_args()
    dataset = args.dataset.resolve()
    rows = load_csv(dataset / "records" / "manifest.csv")
    if not rows:
        raise ValueError("empty materialized manifest")

    seen_processed: dict[str, str] = {}
    hashes: dict[str, int] = {}
    exact_pairs: list[dict[str, object]] = []
    caption_failures: list[str] = []
    for row in rows:
        image_path = dataset / row["image"]
        caption_path = dataset / row["caption_file"]
        if not image_path.is_file() or not caption_path.is_file():
            raise FileNotFoundError(row["dataset_id"])
        actual_sha = sha256(image_path)
        if actual_sha != row["processed_sha256"]:
            raise ValueError(f"processed SHA mismatch: {row['dataset_id']}")
        if actual_sha in seen_processed:
            exact_pairs.append({"left": seen_processed[actual_sha], "right": row["dataset_id"], "processed_sha256": actual_sha})
        else:
            seen_processed[actual_sha] = row["dataset_id"]
        caption = caption_path.read_text(encoding="utf-8").strip()
        if caption != row["caption"] or not caption.startswith("drx_doro, "):
            caption_failures.append(row["dataset_id"])
        hashes[row["dataset_id"]] = dhash(image_path)

    near_pairs: list[dict[str, object]] = []
    for index, left in enumerate(rows):
        for right in rows[index + 1 :]:
            distance = (hashes[left["dataset_id"]] ^ hashes[right["dataset_id"]]).bit_count()
            if distance <= 18:
                near_pairs.append({
                    "left": left["dataset_id"], "left_split": left["split"],
                    "right": right["dataset_id"], "right_split": right["split"],
                    "dhash256_distance": distance,
                })

    train = [row for row in rows if row["split"] == "train"]
    test = [row for row in rows if row["split"] == "test"]
    train_test_near = [pair for pair in near_pairs if pair["left_split"] != pair["right_split"]]
    family_overlap = sorted({row["source_family_id"] for row in train} & {row["source_family_id"] for row in test})
    review_copy_counts = {
        split: len(list((dataset / "review_sources" / split).glob("*")))
        for split in ("train_new", "test")
    }
    total_bytes = sum(path.stat().st_size for path in dataset.rglob("*") if path.is_file())
    report = {
        "dataset_version": dataset.name,
        "state": "candidate_not_frozen",
        "manifest_rows": len(rows),
        "train_rows": len(train),
        "test_rows": len(test),
        "category_counts": dict(sorted(Counter(row["primary_category"] for row in train).items())),
        "review_copy_counts": review_copy_counts,
        "exact_processed_duplicate_pairs": exact_pairs,
        "dhash256_threshold": 18,
        "near_duplicate_pairs": near_pairs,
        "train_test_near_duplicate_pairs": train_test_near,
        "source_family_overlap_train_test": family_overlap,
        "caption_failures": caption_failures,
        "disk_bytes": total_bytes,
        "passed": not exact_pairs and not near_pairs and not family_overlap and not caption_failures and review_copy_counts == {"train_new": 52, "test": 18},
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.write_report:
        target = dataset / "records" / "integrity_audit.json"
        with target.open("x", encoding="utf-8") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
