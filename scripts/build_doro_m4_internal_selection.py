"""Build a non-destructive M4 internal train/test selection manifest.

This does not copy, crop, caption, freeze, or train images. It records the
conservative 52-new-train + 18-test proposal and reports perceptual-near pairs
that must be resolved before materialization.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
LOCAL_CSV = ROOT / "data/doro/train/m4_internal_20260715_work/candidates.csv"
WEB_CSV = ROOT / "data/doro/inbox/workdir/m4_multisource_review_20260715_03/manifest.csv"
LEDGER = ROOT / "data/doro/inbox/review_ledger.csv"
PENDING = ROOT / "data/doro/inbox/pending"
OUTPUT = ROOT / "data/doro/train/m4_internal_20260715_selection_r2"

LOCAL_TRAIN = {
    "cand_0001", "cand_0004", "cand_0009", "cand_0010", "cand_0013",
    "cand_0018", "cand_0027", "cand_0029", "cand_0033", "cand_0036",
    "cand_0038", "cand_0040", "cand_0044", "cand_0045", "cand_0046",
    "cand_0048", "cand_0055", "cand_0058", "cand_0060", "cand_0066",
    "cand_0071", "cand_0073", "cand_0075", "cand_0081", "cand_0086",
    "cand_0104", "cand_0109", "cand_0111", "cand_0114", "cand_0116",
}

LOCAL_TEST = {
    "cand_0006", "cand_0007", "cand_0008", "cand_0015", "cand_0017",
    "cand_0021", "cand_0026", "cand_0028", "cand_0032", "cand_0095",
    "cand_0052", "cand_0056", "cand_0057", "cand_0063", "cand_0074",
    "cand_0087", "cand_0094", "cand_0118",
}

WEB_TRAIN = {
    "bing_07c568eb1fd2.jpg", "bing_142e088fe670.png",
    "bing_233927ac79e7.jpg", "bing_255cee4c8780.jpg",
    "bing_2611a228c589.jpg", "bing_280b929f33d1.jpg",
    "bing_28d2a748aa69.png", "bing_41e9ee549e8e.png",
    "bing_478baf1afcca.jpg", "bing_4920a7625612.jpg",
    "bing_53b833285435.jpg", "bing_62f193252349.jpg",
    "bing_7caabc977008.jpg", "bing_926f1523b3df.jpg",
    "bing_94908a608655.jpg", "bing_a02552a19996.jpg",
    "bing_be36116353ce.jpg", "bing_c3df956bcf70.jpg",
    "bing_e4840c126d20.jpg", "bing_e5a317614039.jpg",
    "bing_ead19adf7eaa.jpg", "bing_ff805a0b7d7b.jpg",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def dhash(path: Path, size: int = 16) -> int:
    with Image.open(path) as image:
        gray = image.convert("L").resize((size + 1, size))
        pixels = list(gray.getdata())
    value = 0
    for y in range(size):
        offset = y * (size + 1)
        for x in range(size):
            value = (value << 1) | int(pixels[offset + x] > pixels[offset + x + 1])
    return value


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUTPUT}")
    OUTPUT.mkdir(parents=True)

    local = {row["candidate_id"]: row for row in read_csv(LOCAL_CSV)}
    web = {row["file"]: row for row in read_csv(WEB_CSV)}
    ledger = {row.get("local_file", ""): row for row in read_csv(LEDGER)}

    missing = (LOCAL_TRAIN | LOCAL_TEST) - local.keys()
    missing_web = WEB_TRAIN - web.keys()
    if missing or missing_web:
        raise ValueError(f"missing local={sorted(missing)} web={sorted(missing_web)}")

    train_rows: list[dict[str, str]] = []
    test_rows: list[dict[str, str]] = []
    for candidate_id in sorted(LOCAL_TRAIN | LOCAL_TEST):
        row = local[candidate_id]
        split = "train_new" if candidate_id in LOCAL_TRAIN else "test"
        out = {
            "selection_id": candidate_id,
            "split": split,
            "source": row["source"],
            "source_family_id": row["source_family_id"],
            "width": row["width"],
            "height": row["height"],
            "sha256": row["sha256"],
            "source_site": row["source_site"],
            "source_post_url": row["source_post_url"],
            "use_scope": "internal_eval_only",
            "license_cleared": "false",
            "review_state": "proposed_requires_crop_caption_near_dedupe",
        }
        (train_rows if split == "train_new" else test_rows).append(out)

    for name in sorted(WEB_TRAIN):
        row = web[name]
        info = ledger.get(name, {})
        source = PENDING / name
        train_rows.append(
            {
                "selection_id": name.rsplit(".", 1)[0],
                "split": "train_new",
                "source": source.relative_to(ROOT).as_posix(),
                "source_family_id": "web_" + hashlib.sha1(
                    (info.get("cdn_url") or name).encode("utf-8")
                ).hexdigest()[:12],
                "width": row["width"],
                "height": row["height"],
                "sha256": row["sha256"],
                "source_site": info.get("source_site", "bing"),
                "source_post_url": info.get("source_post_url", ""),
                "use_scope": "internal_eval_only",
                "license_cleared": "false",
                "review_state": "proposed_requires_crop_caption_near_dedupe",
            }
        )

    if len(train_rows) != 52 or len(test_rows) != 18:
        raise ValueError(f"expected 52 train and 18 test, got {len(train_rows)} and {len(test_rows)}")

    all_rows = train_rows + test_rows
    hashes = {row["selection_id"]: dhash(ROOT / row["source"]) for row in all_rows}
    near_pairs: list[dict[str, object]] = []
    for index, left in enumerate(all_rows):
        for right in all_rows[index + 1 :]:
            distance = (hashes[left["selection_id"]] ^ hashes[right["selection_id"]]).bit_count()
            if distance <= 18:
                near_pairs.append(
                    {
                        "left": left["selection_id"],
                        "left_split": left["split"],
                        "right": right["selection_id"],
                        "right_split": right["split"],
                        "dhash256_distance": distance,
                        "requires_review": True,
                    }
                )

    write_csv(OUTPUT / "train_new_proposal.csv", train_rows)
    write_csv(OUTPUT / "test_proposal.csv", test_rows)
    (OUTPUT / "near_duplicate_review.json").write_text(
        json.dumps(near_pairs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    summary = {
        "state": "proposal_not_frozen",
        "train_new": len(train_rows),
        "test": len(test_rows),
        "local_train": len(LOCAL_TRAIN),
        "web_train": len(WEB_TRAIN),
        "near_pairs_requiring_review": len(near_pairs),
        "trigger_for_caption_stage": "drx_doro",
        "use_scope": "internal_eval_only",
        "license_cleared": False,
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
