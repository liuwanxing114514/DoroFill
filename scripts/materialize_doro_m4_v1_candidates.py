from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from pathlib import Path

from prepare_doro_m4_dataset import ROOT, family_id, load_clean_source_map, sha256


SOURCE_MANIFEST = ROOT / "data" / "doro" / "train" / "v1" / "manifest.csv"
DEFAULT_OUTPUT = ROOT / "data" / "doro" / "train" / "v1_20260715_r1"

# Model review is intentionally conservative because M1's main failure was an
# unstable quadruped body. These images remain copied as candidates, but they
# are not approved for a formal training freeze.
VISUAL_HOLDS = {
    "doro_0005": (2, 1, "tiny subject dominated by a human hand"),
    "doro_0006": (1, 2, "floating blob-like body; quadruped structure is not visible"),
    "doro_0008": (2, 1, "large foreground human/character and heavy subject occlusion"),
    "doro_0009": (2, 1, "extra miniature character on the subject's hair"),
    "doro_0010": (1, 2, "costume obscures the body and reads as an upright mascot"),
    "doro_0013": (1, 2, "diving gear obscures the target body plan"),
    "doro_0016": (1, 2, "human interaction dominates and the visible body is upright"),
    "doro_0021": (1, 2, "extreme round-body variant conflicts with the core body target"),
    "doro_0024": (1, 2, "upright humanized torso and arms"),
    "doro_0025": (1, 2, "upright humanized carrier pose"),
    "doro_0026": (1, 2, "upright humanized rear body"),
    "doro_0027": (1, 2, "upright humanized work pose"),
    "doro_0028": (1, 2, "upright humanized shovel pose"),
    "doro_0029": (1, 2, "upright humanized exhausted pose"),
    "doro_0030": (1, 2, "close crop with human-like arms and hands"),
    "doro_0037": (2, 1, "tight crop and unrelated partial subject at the top edge"),
    "doro_0049": (1, 2, "ornate outfit produces a humanized crawling body"),
    "doro_0059": (1, 2, "costume hides most of the quadruped body"),
    "doro_0060": (1, 2, "superhero pose has human-like arms and body language"),
}

VISUAL_EXCLUDES = {
    "doro_0014": (2, 0, "visible artist signature/date"),
    "doro_0039": (2, 0, "video-game screenshot with channel and platform watermarks"),
    "doro_0044": (1, 0, "upright trophy body and embedded DORO text"),
}


def load_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def review_row(row: dict[str, str], source_map: dict[str, str]) -> dict[str, object]:
    row_id = row["id"]
    width, height = int(row["width"]), int(row["height"])
    copied = min(width, height) >= 512
    identity_score, quality_score = 2, 2
    decision = "include_after_caption_and_permission"
    reason = "clear single-subject Doro candidate with usable visual quality"
    if not copied:
        quality_score = 0
        decision = "exclude_low_resolution"
        reason = f"short edge below 512 ({width}x{height}); recover from a better source or recrop"
    elif row_id in VISUAL_EXCLUDES:
        identity_score, quality_score, reason = VISUAL_EXCLUDES[row_id]
        decision = "exclude_visual"
    elif row_id in VISUAL_HOLDS:
        identity_score, quality_score, reason = VISUAL_HOLDS[row_id]
        decision = "hold_visual"
    family = family_id(row, source_map)
    return {
        "id": row_id,
        "source_image": row["image"],
        "source_clean_file": row["source"],
        "source_family_id": family,
        "layer": row["layer"],
        "style": row["style"],
        "width": width,
        "height": height,
        "identity_score": identity_score,
        "quality_score": quality_score,
        # Existing captions are visually useful, but fail the frozen trigger and
        # controlled-order protocol. They cannot receive a formal passing score.
        "caption_score": 1,
        "caption_protocol": "needs_drx_doro_controlled_order_rewrite",
        "model_decision": decision,
        "model_reason": reason,
        "permission_status": "pending_human",
        "license_cleared": "false",
        "copied_to_candidate_version": "true" if copied else "false",
        "original_caption": row["caption"],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a non-frozen M4 candidate version from the audited 60-image mother set.")
    parser.add_argument("--source-manifest", type=Path, default=SOURCE_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    source_manifest = args.source_manifest.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing candidate version: {output}")

    rows = load_manifest(source_manifest)
    source_map = load_clean_source_map(ROOT)
    reviews = [review_row(row, source_map) for row in rows]
    copied_reviews = [row for row in reviews if row["copied_to_candidate_version"] == "true"]
    decisions = Counter(str(row["model_decision"]) for row in reviews)
    summary = {
        "dataset_version": output.name,
        "state": "candidate_review_not_frozen",
        "source_rows": len(rows),
        "copied_candidate_images": len(copied_reviews),
        "not_copied": len(rows) - len(copied_reviews),
        "decision_counts": dict(sorted(decisions.items())),
        "permission_status": "pending_human",
        "license_cleared": False,
        "trigger_required_for_freeze": "drx_doro",
        "formal_train_ready": 0,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if len(rows) != 60 or len(copied_reviews) != 48:
        raise ValueError(f"expected 60 reviewed and 48 copied candidates, got {len(rows)} and {len(copied_reviews)}")
    if args.dry_run:
        return 0

    output.mkdir(parents=True)
    try:
        review_by_id = {str(row["id"]): row for row in reviews}
        candidate_rows: list[dict[str, object]] = []
        for source_row in rows:
            review = review_by_id[source_row["id"]]
            if review["copied_to_candidate_version"] != "true":
                continue
            source_image = ROOT / source_row["image"]
            source_caption = ROOT / source_row["caption_file"]
            destination_dir = output / "images" / "candidate" / source_row["layer"]
            destination_dir.mkdir(parents=True, exist_ok=True)
            destination_image = destination_dir / source_image.name
            destination_caption = destination_dir / source_caption.name
            shutil.copy2(source_image, destination_image)
            shutil.copy2(source_caption, destination_caption)
            candidate_rows.append(
                {
                    **review,
                    "image": destination_image.relative_to(output).as_posix(),
                    "caption_file": destination_caption.relative_to(output).as_posix(),
                    "sha256": sha256(destination_image),
                }
            )

        review_fields = list(reviews[0])
        with (output / "review_checklist.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=review_fields)
            writer.writeheader()
            writer.writerows(reviews)
        candidate_fields = list(candidate_rows[0])
        with (output / "candidate_manifest.csv").open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=candidate_fields)
            writer.writeheader()
            writer.writerows(candidate_rows)
        with (output / "metadata.jsonl").open("w", encoding="utf-8") as handle:
            for row in candidate_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (output / "README.md").write_text(
            "# Doro M4 V1 candidate review\n\n"
            "状态：候选复核版，尚未冻结，不能直接用于正式训练。\n\n"
            "- 原始母集 60 张；按短边门槛复制 48 张到 `images/candidate/`。\n"
            "- `review_checklist.csv` 包含全部 60 张的模型复核结论。\n"
            "- 版权与许可统一保留为 `pending_human`，不得解释为已获授权。\n"
            "- 现有 caption 使用旧触发词，必须改写为 `drx_doro` 受控顺序并重新评分。\n"
            "- `hold_visual` 与 `exclude_visual` 即使已复制，也不得进入正式冻结集。\n"
            "- 本目录没有 `dataset.toml`，用于防止候选版被误当成可训练冻结集。\n",
            encoding="utf-8",
        )
    except Exception:
        shutil.rmtree(output, ignore_errors=True)
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
