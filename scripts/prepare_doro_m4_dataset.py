from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_MANIFEST = ROOT / "data" / "doro" / "train" / "v1" / "manifest.csv"
DEFAULT_OUTPUT = ROOT / "data" / "doro" / "train" / "v1_20260715_r1"
TRIGGER = "drx_doro"
CAPTION_ORDER_VERSION = "trigger_subject_emotion_action_scene_composition_style_v1"
ALLOWED_SPLITS = {"train", "test"}
ALLOWED_CATEGORIES = {"standard", "emotion", "action", "scene_prop"}
SCORE_FIELDS = ("identity_score", "quality_score", "caption_score")


@dataclass
class AuditResult:
    rows: list[dict[str, str]]
    included: list[dict[str, str]] = field(default_factory=list)
    excluded: list[dict[str, str]] = field(default_factory=list)
    issues: list[dict[str, str]] = field(default_factory=list)
    family_by_id: dict[str, str] = field(default_factory=dict)
    sha256_by_id: dict[str, str] = field(default_factory=dict)
    size_by_id: dict[str, tuple[int, int]] = field(default_factory=dict)

    def add_issue(self, row_id: str, code: str, detail: str) -> None:
        self.issues.append({"id": row_id, "code": code, "detail": detail})

    def summary(self, output: Path) -> dict[str, object]:
        train = [row for row in self.included if row.get("split", "").strip() == "train"]
        test = [row for row in self.included if row.get("split", "").strip() == "test"]
        return {
            "source_rows": len(self.rows),
            "requested_include": len(self.included),
            "explicit_exclude": len(self.excluded),
            "train_rows": len(train),
            "test_rows": len(test),
            "families": len(set(self.family_by_id.values())),
            "issue_count": len(self.issues),
            "issue_counts": dict(sorted(Counter(item["code"] for item in self.issues).items())),
            "category_counts": dict(sorted(Counter(row.get("category", "") for row in train).items())),
            "output": str(output),
            "output_exists": output.exists(),
            "ready_to_materialize": not self.issues and 100 <= len(train) <= 140 and 15 <= len(test) <= 20,
        }


def parse_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y"}


def repository_path(value: str, root: Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_clean_source_map(root: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    ledgers = (
        root / "data" / "doro" / "clean" / "cleaning_ledger.csv",
        root / "data" / "doro" / "clean" / "batch_02" / "cleaning_ledger.csv",
    )
    for ledger in ledgers:
        if not ledger.is_file():
            continue
        with ledger.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                output_file = (row.get("output_file") or "").replace("\\", "/")
                source_file = (row.get("source_file") or "").replace("\\", "/")
                if output_file and source_file:
                    mapping[output_file] = source_file
    return mapping


def family_id(row: dict[str, str], clean_source_map: dict[str, str]) -> str:
    explicit = row.get("source_family_id", "").strip()
    if explicit:
        return explicit
    source = row.get("source", "").replace("\\", "/").strip()
    original = clean_source_map.get(source, "")
    key = original or row.get("source_url", "").strip() or source or row.get("image", "").strip()
    return "family_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def audit_manifest(path: Path, root: Path = ROOT) -> AuditResult:
    rows = load_manifest(path)
    result = AuditResult(rows=rows)
    source_map = load_clean_source_map(root)
    seen_ids: set[str] = set()
    seen_hashes: dict[str, str] = {}
    family_splits: defaultdict[str, set[str]] = defaultdict(set)

    for index, row in enumerate(rows, start=1):
        row_id = row.get("id", "").strip() or f"row_{index:04d}"
        disposition = row.get("disposition", "include").strip().lower() or "include"
        if disposition == "exclude":
            result.excluded.append(row)
            continue
        if disposition != "include":
            result.add_issue(row_id, "invalid_disposition", disposition)
            continue
        result.included.append(row)

        if row_id in seen_ids:
            result.add_issue(row_id, "duplicate_id", row_id)
        seen_ids.add(row_id)

        split = row.get("split", "").strip()
        if split not in ALLOWED_SPLITS:
            result.add_issue(row_id, "missing_or_invalid_split", split or "missing")
        category = row.get("category", "").strip()
        if category not in ALLOWED_CATEGORIES:
            result.add_issue(row_id, "missing_or_invalid_category", category or "missing")
        if not parse_bool(row.get("license_cleared", "")):
            result.add_issue(row_id, "license_not_cleared", "license_cleared must be true")
        for required in ("source_type", "author", "permission_id"):
            if not row.get(required, "").strip():
                result.add_issue(row_id, f"missing_{required}", required)
        for score_field in SCORE_FIELDS:
            value = row.get(score_field, "").strip()
            try:
                score = int(value)
            except ValueError:
                result.add_issue(row_id, f"missing_or_invalid_{score_field}", value or "missing")
                continue
            if score != 2:
                result.add_issue(row_id, f"nonpassing_{score_field}", str(score))

        caption = row.get("caption", "").strip()
        if not caption.startswith(f"{TRIGGER},"):
            result.add_issue(row_id, "invalid_trigger", caption.split(",", 1)[0] if caption else "missing")
        if row.get("caption_order_version", "").strip() != CAPTION_ORDER_VERSION:
            result.add_issue(row_id, "invalid_caption_order", row.get("caption_order_version", "") or "missing")

        image_value = row.get("image", "").strip()
        caption_value = row.get("caption_file", "").strip()
        image_path = repository_path(image_value, root) if image_value else Path()
        caption_path = repository_path(caption_value, root) if caption_value else Path()
        if not image_value or not image_path.is_file():
            result.add_issue(row_id, "missing_image", image_value or "missing")
        else:
            try:
                with Image.open(image_path) as image:
                    image.verify()
                with Image.open(image_path) as image:
                    width, height = image.size
                result.size_by_id[row_id] = (width, height)
                if min(width, height) < 512:
                    result.add_issue(row_id, "low_resolution", f"{width}x{height}")
                digest = sha256(image_path)
                result.sha256_by_id[row_id] = digest
                if digest in seen_hashes:
                    result.add_issue(row_id, "exact_duplicate", seen_hashes[digest])
                else:
                    seen_hashes[digest] = row_id
            except Exception as error:
                result.add_issue(row_id, "invalid_image", type(error).__name__)
        if not caption_value or not caption_path.is_file():
            result.add_issue(row_id, "missing_caption_file", caption_value or "missing")
        else:
            file_caption = caption_path.read_text(encoding="utf-8").strip()
            if file_caption != caption:
                result.add_issue(row_id, "caption_file_mismatch", caption_value)

        family = family_id(row, source_map)
        result.family_by_id[row_id] = family
        if split in ALLOWED_SPLITS:
            family_splits[family].add(split)

    for family, splits in family_splits.items():
        if len(splits) > 1:
            result.add_issue(family, "family_split_leakage", ",".join(sorted(splits)))

    train_count = sum(row.get("split", "").strip() == "train" for row in result.included)
    test_count = sum(row.get("split", "").strip() == "test" for row in result.included)
    if not 100 <= train_count <= 140:
        result.add_issue("dataset", "train_count_outside_plan", str(train_count))
    if not 15 <= test_count <= 20:
        result.add_issue("dataset", "test_count_outside_plan", str(test_count))
    return result


def write_dataset_toml(destination: Path, rows: list[dict[str, str]]) -> None:
    layers = sorted({row.get("layer", "default").strip() or "default" for row in rows if row["split"] == "train"})
    lines = [
        "[general]",
        "resolution = 1024",
        'caption_extension = ".txt"',
        "shuffle_caption = true",
        "keep_tokens = 1",
        "enable_bucket = true",
        "bucket_no_upscale = false",
        "min_bucket_reso = 256",
        "max_bucket_reso = 2048",
        "",
        "[[datasets]]",
        "batch_size = 1",
    ]
    for layer in layers:
        lines.extend(
            [
                "",
                "  [[datasets.subsets]]",
                f'  image_dir = "images/train/{layer}"',
                "  num_repeats = 1",
            ]
        )
    destination.write_text("\n".join(lines) + "\n", encoding="utf-8")


def materialize(result: AuditResult, output: Path, root: Path = ROOT) -> None:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    if result.issues:
        raise ValueError(f"manifest has {len(result.issues)} blocking issue(s); run --dry-run")
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    try:
        manifest_rows: list[dict[str, object]] = []
        for row in result.included:
            row_id = row["id"].strip()
            split = row["split"].strip()
            layer = row.get("layer", "default").strip() or "default"
            source_image = repository_path(row["image"], root)
            suffix = source_image.suffix.lower()
            destination_dir = stage / "images" / split / layer
            destination_dir.mkdir(parents=True, exist_ok=True)
            destination_image = destination_dir / f"{row_id}{suffix}"
            destination_caption = destination_dir / f"{row_id}.txt"
            shutil.copy2(source_image, destination_image)
            destination_caption.write_text(row["caption"].strip() + "\n", encoding="utf-8")
            width, height = result.size_by_id[row_id]
            manifest_rows.append(
                {
                    **row,
                    "image": destination_image.relative_to(stage).as_posix(),
                    "caption_file": destination_caption.relative_to(stage).as_posix(),
                    "source_family_id": result.family_by_id[row_id],
                    "sha256": result.sha256_by_id[row_id],
                    "width": width,
                    "height": height,
                }
            )

        fieldnames = list(dict.fromkeys(key for row in manifest_rows for key in row))
        with (stage / "manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(manifest_rows)
        with (stage / "metadata.jsonl").open("w", encoding="utf-8") as handle:
            for row in manifest_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        summary = result.summary(output)
        summary["dataset_version"] = output.name
        summary["trigger_token"] = TRIGGER
        summary["caption_order_version"] = CAPTION_ORDER_VERSION
        (stage / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        write_dataset_toml(stage / "dataset.toml", result.included)
        stage.replace(output)
    except Exception:
        shutil.rmtree(stage, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate and freeze a versioned Doro M4 dataset without overwriting prior data.")
    parser.add_argument("--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true", help="audit only; do not create directories or copy files")
    parser.add_argument("--issues-limit", type=int, default=20)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_manifest = args.source_manifest.resolve()
    output = args.output.resolve()
    if not source_manifest.is_file():
        print(f"missing source manifest: {source_manifest}", file=sys.stderr)
        return 2
    result = audit_manifest(source_manifest)
    payload = result.summary(output)
    payload["sample_issues"] = result.issues[: max(0, args.issues_limit)]
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if args.dry_run:
        return 0
    if output.exists():
        print(f"refusing to overwrite existing output: {output}", file=sys.stderr)
        return 2
    if result.issues:
        print("manifest is not ready; no files written", file=sys.stderr)
        return 2
    materialize(result, output)
    print(f"created {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
