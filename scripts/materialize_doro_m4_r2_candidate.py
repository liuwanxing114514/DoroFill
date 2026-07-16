from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import uuid
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
R2_DIR = ROOT / "data" / "doro" / "train" / "m4_internal_20260715_selection_r2"
R1_DIR = ROOT / "data" / "doro" / "train" / "v1_20260715_r1"
DEFAULT_OUTPUT = ROOT / "data" / "doro" / "train" / "v1_20260715_r2_candidate"
TRIGGER = "drx_doro"
TARGETS = {"standard": 25, "emotion": 30, "action": 30, "scene": 15}


def spec(category: str, caption: str, *, crop: tuple[float, float, float, float] | None = None) -> dict[str, object]:
    return {"decision": "include", "category": category, "caption": caption, "crop": crop}


def reject(reason: str) -> dict[str, object]:
    return {"decision": "exclude", "reason": reason}


# Fractions are left, top, right, bottom in EXIF-corrected source coordinates.
# Every non-trivial crop was chosen during the 2026-07-15 model review to remove
# text, watermarks, extra panels, or unrelated subjects without inventing pixels.
NEW_SPECS: dict[str, dict[str, object]] = {
    "cand_0001": spec("standard", "drx_doro, white quadruped creature with pink hair and purple eyes, neutral expression, standing still, plain studio setting, full body front three-quarter view, product photograph"),
    "cand_0004": reject("processed image is a dHash-256 near duplicate of old_doro_0048"),
    "cand_0009": spec("action", "drx_doro, white upright creature with pink hair and a purple bow, reflective mood, walking away, outdoor pavement with scattered fruit, full body rear view, mixed-media illustration", crop=(0.54, 0.45, 1.0, 1.0)),
    "cand_0010": spec("emotion", "drx_doro, white creature with pink hair and purple eyes, gloomy expression, sitting in grass, leafy outdoor setting, full body front view, 2d illustration", crop=(0.43, 0.10, 1.0, 0.95)),
    "cand_0013": spec("standard", "drx_doro, white quadruped creature with pink hair and purple eyes, neutral expression, standing still, mauve studio background, full body front three-quarter view, 3d render", crop=(0.0, 0.12, 0.51, 0.97)),
    "cand_0018": reject("subject is too small and soft after any viable crop"),
    "cand_0027": reject("three-frame promotional collage; a clean crop would leave insufficient subject detail"),
    "cand_0029": spec("standard", "drx_doro, white quadruped plush creature with pink hair and purple eyes, neutral expression, standing still, plain indoor setting, full body front view, product photograph"),
    "cand_0033": reject("usable close crop retains an embedded vehicle number"),
    "cand_0036": spec("standard", "drx_doro, white quadruped figure with pink hair and purple eyes, neutral expression, standing still, indoor display plate, full body side view, product photograph", crop=(0.49, 0.22, 1.0, 0.90)),
    "cand_0038": spec("emotion", "drx_doro, white upright keychain figure with pink hair and purple eyes, crying expression, hanging from a keychain, plain white background, full body front view, product photograph", crop=(0.0, 0.0, 0.64, 0.78)),
    "cand_0040": reject("packaging layout contains prominent text and a pedestal body variant"),
    "cand_0044": reject("three-view product collage cannot yield a clean 512-pixel single-subject crop"),
    "cand_0045": spec("action", "drx_doro, white quadruped snow figure with pink hair, calm expression, resting in snow, miniature winter scene, full body front three-quarter view, product photograph", crop=(0.0, 0.16, 1.0, 0.84)),
    "cand_0046": reject("prominent promotional text remains attached to the only usable subject crop"),
    "cand_0048": reject("subject is too small and blurred after cropping the surrounding workspace"),
    "cand_0055": spec("emotion", "drx_doro, white creature with pink hair and purple eyes, sad tearful expression, curled under a blanket, dark shelter with oranges, full body side view, 2d illustration", crop=(0.25, 0.0, 1.0, 1.0)),
    "cand_0058": spec("action", "drx_doro, white quadruped creature with pink hair and purple eyes, furious crying expression, spraying streams of water, stone ground, full body action view, 2d illustration"),
    "cand_0060": spec("emotion", "drx_doro, white creature with pink hair and purple eyes, frightened tearful expression, hiding beside a sleeping cat, rainy shelter, full body front view, sketch illustration", crop=(0.0, 0.0, 0.82, 0.75)),
    "cand_0066": spec("action", "drx_doro, white creature with pink hair and purple eyes, eager expression, eating a large hamburger, plain background, face and upper body close-up, digital illustration"),
    "cand_0071": reject("two-panel comic crop retains a second partial Doro and an artist mark"),
    "cand_0073": reject("comic panels contain multiple characters and cannot isolate a clean target"),
    "cand_0075": spec("scene", "drx_doro, white upright creature with pink hair and purple eyes, proud happy expression, wearing a frilled dress beside a cat, celebratory props, full body front view, 2d illustration", crop=(0.32, 0.27, 0.88, 0.89)),
    "cand_0081": reject("two overlapping Doro bodies cannot be separated without severe truncation"),
    "cand_0086": reject("source contains a bright green block artifact above the subject"),
    "cand_0104": reject("target remains surrounded by many unrelated plush characters"),
    "cand_0109": reject("single-pose crop retains clipped fragments from the surrounding collage"),
    "cand_0111": spec("emotion", "drx_doro, white creature with pink hair and purple eyes, lonely tearful expression, sitting with an orange, starry night orchard, full body wide shot, 2d illustration"),
    "cand_0114": reject("comic composition contains two scale-conflicting Doro depictions"),
    "cand_0116": spec("scene", "drx_doro, white creature with pink hair and purple eyes, relaxed expression, soaking inside a warm drink, cup on a tabletop, full body high-angle view, digital illustration"),
    "bing_07c568eb1fd2": reject("516-pixel source includes a second partial Doro; removal drops below the quality floor"),
    "bing_142e088fe670": reject("processed image is a dHash-256 near duplicate of old_doro_0038"),
    "bing_233927ac79e7": spec("scene", "drx_doro, white quadruped figure with pink hair and purple eyes, neutral expression, standing on a desk, stationery and oranges, full body front view, product photograph", crop=(0.0, 0.0, 1.0, 0.78)),
    "bing_255cee4c8780": reject("two-view upright body sheet cannot produce a clean 512-pixel single-subject crop"),
    "bing_2611a228c589": spec("standard", "drx_doro, white quadruped figure with pink hair and purple eyes, neutral expression, standing still, gray studio background, full body front view, product photograph"),
    "bing_280b929f33d1": spec("standard", "drx_doro, white quadruped figure with pink hair and a large bow, neutral expression, standing still, gray studio background, full body rear view, product photograph"),
    "bing_28d2a748aa69": spec("scene", "drx_doro, white upright creature with pink hair and purple eyes, neutral expression, wearing a white frilled costume, dark studio background, full body front three-quarter view, 3d render"),
    "bing_41e9ee549e8e": spec("action", "drx_doro, white upright creature with pink hair and purple eyes, cheerful expression, stretching both arms upward, wooden tabletop, full body front view, 3d render", crop=(0.0, 0.15, 0.46, 1.0)),
    "bing_478baf1afcca": spec("standard", "drx_doro, white quadruped plush creature with pink hair and purple eyes, neutral expression, standing still, plain white background, full body front three-quarter view, product photograph"),
    "bing_4920a7625612": spec("scene", "drx_doro, white quadruped figure with pink hair and a large bow, neutral expression, receiving a coin, gray studio background, full body rear three-quarter view, product photograph", crop=(0.0, 0.0, 1.0, 0.94)),
    "bing_53b833285435": spec("standard", "drx_doro, white quadruped figure with pink hair and purple eyes, neutral expression, standing still, white fabric background, full body front three-quarter view, product photograph"),
    "bing_62f193252349": spec("standard", "drx_doro, white quadruped plush creature with pink hair and purple eyes, neutral expression, standing still, plain white background, full body front three-quarter view, product photograph"),
    "bing_7caabc977008": spec("standard", "drx_doro, white quadruped creature with pink hair and purple eyes, neutral expression, standing still, orange studio background, full body front three-quarter view, 3d render"),
    "bing_926f1523b3df": spec("standard", "drx_doro, white quadruped figure with pink hair and purple eyes, neutral expression, standing still, pink studio background, full body side three-quarter view, 3d render", crop=(0.0, 0.05, 1.0, 1.0)),
    "bing_94908a608655": reject("four-figure expression collage leaves each crop below the detail floor"),
    "bing_a02552a19996": reject("two-body promotional layout contains embedded text and overlapping silhouettes"),
    "bing_be36116353ce": spec("action", "drx_doro, white upright figure with pink hair and purple eyes, determined expression, lifting a trash-bin lid, nighttime alley props, full body side view, product photograph", crop=(0.43, 0.12, 1.0, 0.88)),
    "bing_c3df956bcf70": reject("removing the bottom watermark leaves a 506-pixel short edge below the formal 512-pixel floor"),
    "bing_e4840c126d20": spec("action", "drx_doro, white quadruped figure with pink hair and purple eyes, neutral expression, walking forward, gray studio background, full body front view, product photograph", crop=(0.0, 0.10, 1.0, 0.75)),
    "bing_e5a317614039": spec("emotion", "drx_doro, white quadruped creature with pink hair and purple eyes, confused expression, standing still, plain white background, face and body close-up, digital illustration", crop=(0.215, 0.0, 0.82, 0.92)),
    "bing_ead19adf7eaa": spec("standard", "drx_doro, white quadruped figure with pink hair and purple eyes, neutral expression, standing still, white fabric background, full body front view, product photograph"),
    "bing_ff805a0b7d7b": spec("standard", "drx_doro, white quadruped plush creature with pink hair and purple eyes, neutral expression, standing still, plain white background, full body front three-quarter view, product photograph"),
}


OLD_HOLD_PASS = {
    "doro_0006", "doro_0010", "doro_0013", "doro_0016", "doro_0021",
    "doro_0024", "doro_0025", "doro_0026", "doro_0027", "doro_0028",
    "doro_0029", "doro_0030", "doro_0049", "doro_0059", "doro_0060",
}
OLD_HOLD_REJECT = {
    "doro_0005": "subject is dominated by a human hand and has no usable body detail",
    "doro_0008": "severe occlusion by an unrelated foreground character",
    "doro_0009": "second miniature Doro is attached to the main subject's hair",
    "doro_0037": "tight crop retains an unrelated partial subject at the top edge",
}


TEST_CAPTIONS = {
    "cand_0006": "drx_doro, white upright creature with pink hair and purple eyes, pleading expression, holding a large gold coin, plain white background, full body front view, 2d illustration",
    "cand_0007": "drx_doro, white upright creature with pink hair and purple eyes, excited expression, hugging a small pink doll, plain white background, full body front view, 2d illustration",
    "cand_0008": "drx_doro, white upright creature with pink hair and purple eyes, shouting expression, spreading both arms, plain white background with visible text, full body front view, 2d illustration",
    "cand_0015": "drx_doro, six small white quadruped figures with varied hair colors, neutral expressions, standing in a lineup, plain studio background, grouped full body view, product photograph",
    "cand_0017": "drx_doro, pink-haired and gray-haired quadruped figures, neutral expressions, standing together, indoor cloth setting, grouped full body view, product photograph",
    "cand_0021": "drx_doro, crowd of small pink-haired white creatures, attentive expressions, facing a raised stage, dark auditorium, wide crowd view, 2d illustration",
    "cand_0026": "drx_doro, group of small quadruped figures with varied hair colors, neutral expressions, standing together, outdoor product display, grouped full body view, product photograph",
    "cand_0028": "drx_doro, three round plush creatures with varied hair colors, neutral expressions, resting on a sofa, indoor room, grouped front view, product photograph",
    "cand_0032": "drx_doro, pink-haired and white-haired quadruped creatures, happy expressions, standing beside a roll cake, plain white background with visible text, grouped full body view, 2d illustration",
    "cand_0052": "drx_doro, white creature with pink hair and purple eyes, determined expression, carrying a blonde armored character, dynamic battle scene, full body action view, 2d illustration",
    "cand_0056": "drx_doro, white creature with pink hair and purple eyes, uncomfortable expression, having its nose stretched by another chibi character, plain white background, grouped side view, 2d illustration",
    "cand_0057": "drx_doro, small white creature with pink hair and purple eyes, sleeping expression, lying beside a gift-holding character, nighttime indoor scene, grouped full body view, 2d illustration",
    "cand_0063": "drx_doro, small white creature with pink hair and purple eyes, cheerful expression, being held by another character, colorful poster background with visible text, grouped full body view, 2d illustration",
    "cand_0074": "drx_doro, white creature with pink hair and purple eyes, proud expression, holding a pink crystal beside a tall man, plain white background, grouped full body view, 2d illustration",
    "cand_0087": "drx_doro, several white creatures with pink hair and purple eyes, calm expressions, standing with an upright adult form and stroller, plain white background, grouped full body view, 2d illustration",
    "cand_0094": "drx_doro, white creature with pink hair and purple eyes, exhausted expression, lying on a station floor beside a red-haired creature, transit platform, grouped high-angle view, 2d illustration",
    "cand_0095": "drx_doro, white upright creature with pink hair and purple eyes, happy expression, eating spaghetti, warm restaurant interior, upper body front view, digital illustration",
    "cand_0118": "drx_doro, small white creature with pink hair and purple eyes, focused expression, drinking from a blue cup beside a dark-haired woman, indoor room, grouped full body view, 2d illustration",
}


EMOTION_OLD = {"doro_0002", "doro_0003", "doro_0023", "doro_0032", "doro_0036", "doro_0021", "doro_0024", "doro_0029", "doro_0030"}
SCENE_OLD = {"doro_0012", "doro_0040", "doro_0046", "doro_0010", "doro_0049", "doro_0059", "doro_0060"}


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


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return [dict(row) for row in csv.DictReader(handle)]


def controlled_old_caption(original: str) -> str:
    parts = [part.strip() for part in original.split(",")]
    style = "2d illustration"
    if "3d render" in parts:
        style = "3d render"
    details = [part for part in parts if part not in {"doro_character", "2d illustration", "3d render", "white quadruped body", "pink fluffy hair", "purple eyes"}]
    expression_markers = ("expression", "eyes")
    composition_markers = ("view", "full body", "close-up")
    expressions = [part for part in details if any(marker in part for marker in expression_markers)]
    compositions = [part for part in details if any(marker in part for marker in composition_markers)]
    middle = [part for part in details if part not in expressions and part not in compositions]
    if not expressions:
        expressions = ["neutral expression"]
    if not middle:
        middle = ["standing still", "plain background"]
    if not compositions:
        compositions = ["full body view"]
    return ", ".join([
        TRIGGER,
        "white creature with pink hair and purple eyes",
        *expressions,
        *middle,
        *compositions,
        style,
    ])


def old_category(row: dict[str, str]) -> str:
    row_id = row["id"]
    if row_id in EMOTION_OLD:
        return "emotion"
    if row_id in SCENE_OLD:
        return "scene"
    if row["layer"] in {"2d_core", "3d_render"}:
        return "standard"
    return "action"


def normalized_crop(image: Image.Image, crop: object) -> tuple[Image.Image, list[int]]:
    width, height = image.size
    if crop is None:
        return image, [0, 0, width, height]
    left, top, right, bottom = (float(value) for value in crop)  # type: ignore[arg-type]
    box = [round(left * width), round(top * height), round(right * width), round(bottom * height)]
    if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height):
        raise ValueError(f"invalid crop {box} for {width}x{height}")
    return image.crop(tuple(box)), box


def process_image(source: Path, destination: Path, crop: object) -> dict[str, object]:
    with Image.open(source) as opened:
        image = ImageOps.exif_transpose(opened).convert("RGB")
        original_size = image.size
        image, crop_box = normalized_crop(image, crop)
        if min(image.size) < 512:
            raise ValueError(f"processed short edge below 512 for {source}: {image.size}")
        if max(image.size) > 2048:
            scale = 2048 / max(image.size)
            image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination, format="PNG", optimize=True)
        return {
            "source_width": original_size[0], "source_height": original_size[1],
            "crop_box": crop_box, "processed_width": image.width, "processed_height": image.height,
            "processed_sha256": sha256(destination), "processing": "exif_transpose;RGB;crop;max_edge_2048;PNG",
        }


def verify_proposal_rows(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    verified: list[dict[str, object]] = []
    for row in rows:
        source = ROOT / row["source"]
        if not source.is_file():
            raise FileNotFoundError(source)
        actual_sha = sha256(source)
        if actual_sha != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {row['selection_id']}")
        with Image.open(source) as image:
            width, height = ImageOps.exif_transpose(image).size
        if (width, height) != (int(row["width"]), int(row["height"])):
            raise ValueError(f"dimension mismatch for {row['selection_id']}: {(width, height)}")
        verified.append({"selection_id": row["selection_id"], "source": row["source"], "sha256": actual_sha, "width": width, "height": height})
    return verified


def copy_no_overwrite(source: Path, destination: Path) -> None:
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError(f"refusing to write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Safely materialize the reviewed Doro M4 R2 candidate dataset.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing candidate version: {output}")

    train_new = load_csv(R2_DIR / "train_new_proposal.csv")
    test_rows = load_csv(R2_DIR / "test_proposal.csv")
    r1_reviews = load_csv(R1_DIR / "review_checklist.csv")
    r1_candidates = {row["id"]: row for row in load_csv(R1_DIR / "candidate_manifest.csv")}
    verify_proposal_rows(train_new)
    verify_proposal_rows(test_rows)

    train_ids = {row["selection_id"] for row in train_new}
    if train_ids != set(NEW_SPECS):
        raise ValueError(f"review coverage mismatch: missing={sorted(train_ids - set(NEW_SPECS))}, extra={sorted(set(NEW_SPECS) - train_ids)}")
    test_ids = {row["selection_id"] for row in test_rows}
    if test_ids != set(TEST_CAPTIONS):
        raise ValueError("test caption coverage mismatch")
    if {row["sha256"] for row in train_new} & {row["sha256"] for row in test_rows}:
        raise ValueError("R2 train/test exact hash overlap")
    if {row["source_family_id"] for row in train_new} & {row["source_family_id"] for row in test_rows}:
        raise ValueError("R2 train/test source-family overlap")

    old_include = [row for row in r1_reviews if row["model_decision"] == "include_after_caption_and_permission"]
    old_holds = [row for row in r1_reviews if row["model_decision"] == "hold_visual"]
    if len(old_include) != 26 or len(old_holds) != 19:
        raise ValueError("unexpected R1 review counts")
    if {row["id"] for row in old_holds} != OLD_HOLD_PASS | set(OLD_HOLD_REJECT):
        raise ValueError("old hold decision coverage mismatch")

    old_train = old_include + [row for row in old_holds if row["id"] in OLD_HOLD_PASS]
    new_train = [row for row in train_new if NEW_SPECS[row["selection_id"]]["decision"] == "include"]
    summary = {
        "dataset_version": output.name,
        "state": "candidate_not_frozen",
        "old_high_confidence": len(old_include),
        "old_hold_passed": len(OLD_HOLD_PASS),
        "old_hold_rejected": len(OLD_HOLD_REJECT),
        "new_proposals": len(train_new),
        "new_passed": len(new_train),
        "new_rejected": len(train_new) - len(new_train),
        "formal_usable_train": len(old_train) + len(new_train),
        "test_images": len(test_rows),
        "trigger": TRIGGER,
        "license_scope": "internal_eval_only; user will complete rights review",
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.dry_run:
        return 0

    staging = output.with_name(f".{output.name}.staging-{uuid.uuid4().hex[:8]}")
    if staging.exists():
        raise FileExistsError(staging)
    staging.mkdir(parents=True)
    try:
        manifest: list[dict[str, object]] = []
        review_rows: list[dict[str, object]] = []

        # Preserve exact R2 source bytes for the full approved 52+18 review bundle.
        for split, rows in (("train_new", train_new), ("test", test_rows)):
            for row in rows:
                source = ROOT / row["source"]
                destination = staging / "review_sources" / split / source.name
                copy_no_overwrite(source, destination)

        for row in old_train:
            source_row = r1_candidates[row["id"]]
            source = R1_DIR / source_row["image"]
            caption = controlled_old_caption(row["original_caption"])
            category = old_category(row)
            destination = staging / "images" / "train" / category / f"old_{row['id']}.png"
            processed = process_image(source, destination, None)
            caption_path = destination.with_suffix(".txt")
            caption_path.write_text(caption + "\n", encoding="utf-8")
            manifest.append({
                "dataset_id": f"old_{row['id']}", "split": "train", "primary_category": category,
                "source": row["source_image"], "source_url": "", "source_family_id": row["source_family_id"],
                "source_sha256": sha256(source), "image": destination.relative_to(staging).as_posix(),
                "caption_file": caption_path.relative_to(staging).as_posix(), "caption": caption,
                "identity_score": 2, "quality_score": 2, "caption_score": 2,
                "license_cleared": False, "use_scope": "internal_eval_only", **processed,
            })

        for row in train_new:
            item = NEW_SPECS[row["selection_id"]]
            review_rows.append({
                "selection_id": row["selection_id"], "source": row["source"],
                "source_family_id": row["source_family_id"], "source_sha256": row["sha256"],
                "model_decision": item["decision"], "model_reason": item.get("reason", "identity and quality pass after the recorded crop"),
                "primary_category": item.get("category", ""), "crop_fraction": json.dumps(item.get("crop")),
                "identity_score": 2 if item["decision"] == "include" else 1,
                "quality_score": 2 if item["decision"] == "include" else 0,
                "caption_score": 2 if item["decision"] == "include" else 0,
                "license_cleared": False, "use_scope": row["use_scope"],
            })
            if item["decision"] != "include":
                continue
            source = ROOT / row["source"]
            category = str(item["category"])
            destination = staging / "images" / "train" / category / f"new_{row['selection_id']}.png"
            processed = process_image(source, destination, item.get("crop"))
            caption = str(item["caption"])
            caption_path = destination.with_suffix(".txt")
            caption_path.write_text(caption + "\n", encoding="utf-8")
            manifest.append({
                "dataset_id": f"new_{row['selection_id']}", "split": "train", "primary_category": category,
                "source": row["source"], "source_url": row["source_post_url"], "source_family_id": row["source_family_id"],
                "source_sha256": row["sha256"], "image": destination.relative_to(staging).as_posix(),
                "caption_file": caption_path.relative_to(staging).as_posix(), "caption": caption,
                "identity_score": 2, "quality_score": 2, "caption_score": 2,
                "license_cleared": False, "use_scope": row["use_scope"], **processed,
            })

        for row in test_rows:
            source = ROOT / row["source"]
            destination = staging / "images" / "test" / f"test_{row['selection_id']}.png"
            processed = process_image(source, destination, None)
            caption = TEST_CAPTIONS[row["selection_id"]]
            caption_path = destination.with_suffix(".txt")
            caption_path.write_text(caption + "\n", encoding="utf-8")
            manifest.append({
                "dataset_id": f"test_{row['selection_id']}", "split": "test", "primary_category": "evaluation",
                "source": row["source"], "source_url": row["source_post_url"], "source_family_id": row["source_family_id"],
                "source_sha256": row["sha256"], "image": destination.relative_to(staging).as_posix(),
                "caption_file": caption_path.relative_to(staging).as_posix(), "caption": caption,
                "identity_score": 2, "quality_score": 1, "caption_score": 2,
                "license_cleared": False, "use_scope": row["use_scope"], **processed,
            })

        train_manifest = [row for row in manifest if row["split"] == "train"]
        test_manifest = [row for row in manifest if row["split"] == "test"]
        if len(train_manifest) != summary["formal_usable_train"] or len(test_manifest) != 18:
            raise ValueError("materialized count mismatch")
        if any(not str(row["caption"]).startswith(f"{TRIGGER}, ") for row in manifest):
            raise ValueError("caption trigger violation")
        if len({row["source_sha256"] for row in manifest}) != len(manifest):
            raise ValueError("exact source duplicate in materialized manifest")
        train_families = {row["source_family_id"] for row in train_manifest}
        test_families = {row["source_family_id"] for row in test_manifest}
        if train_families & test_families:
            raise ValueError("materialized train/test source-family overlap")

        perceptual_hashes = {
            str(row["dataset_id"]): dhash(staging / str(row["image"]))
            for row in manifest
        }
        near_pairs: list[dict[str, object]] = []
        for index, left in enumerate(manifest):
            for right in manifest[index + 1 :]:
                distance = (perceptual_hashes[str(left["dataset_id"])] ^ perceptual_hashes[str(right["dataset_id"])]).bit_count()
                if distance <= 18:
                    near_pairs.append({
                        "left": left["dataset_id"], "left_split": left["split"],
                        "right": right["dataset_id"], "right_split": right["split"],
                        "dhash256_distance": distance,
                    })
        if near_pairs:
            raise ValueError(f"processed perceptual near duplicates at dHash-256 <= 18: {near_pairs}")

        counts = Counter(str(row["primary_category"]) for row in train_manifest)
        summary["category_counts"] = dict(sorted(counts.items()))
        summary["category_gaps_to_100_target"] = {key: max(0, target - counts[key]) for key, target in TARGETS.items()}
        summary["gap_to_100"] = max(0, 100 - len(train_manifest))
        summary["gap_to_140"] = max(0, 140 - len(train_manifest))
        summary["caption_trigger_compliance"] = f"{len(manifest)}/{len(manifest)}"
        summary["caption_score_2_train"] = f"{len(train_manifest)}/{len(train_manifest)}"
        summary["exact_hash_overlap_train_test"] = 0
        summary["source_family_overlap_train_test"] = 0
        summary["processed_dhash256_near_duplicate_pairs"] = 0
        summary["candidate_frozen"] = False

        write_csv(staging / "records" / "manifest.csv", manifest)
        write_csv(staging / "records" / "new_train_review.csv", review_rows)
        old_hold_rows = []
        for row in old_holds:
            passed = row["id"] in OLD_HOLD_PASS
            old_hold_rows.append({
                "id": row["id"], "source_image": row["source_image"], "source_family_id": row["source_family_id"],
                "previous_decision": row["model_decision"], "final_decision": "include" if passed else "exclude",
                "final_reason": "humanized or costume body accepted as a labeled action/variant" if passed else OLD_HOLD_REJECT[row["id"]],
                "identity_score": 2 if passed else 1, "quality_score": 2 if passed else 0,
                "caption_score": 2 if passed else 0,
            })
        write_csv(staging / "records" / "mother_hold_review.csv", old_hold_rows)
        with (staging / "records" / "metadata.jsonl").open("x", encoding="utf-8") as handle:
            for row in manifest:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        (staging / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (staging / "AUDIT_REPORT.md").write_text(
            "# Doro M4 R2 candidate audit\n\n"
            "状态：候选版，**尚未冻结，不得直接启动正式训练**。\n\n"
            f"- 正式可用训练候选：{len(train_manifest)} 张；距离 100 张缺 {summary['gap_to_100']} 张，距离 140 张缺 {summary['gap_to_140']} 张。\n"
            f"- 母集 19 张待确认：通过 {len(OLD_HOLD_PASS)} 张，淘汰 {len(OLD_HOLD_REJECT)} 张。\n"
            f"- R2 新训练提案：通过 {len(new_train)} 张，淘汰 {len(train_new) - len(new_train)} 张。\n"
            f"- 独立测试图：{len(test_manifest)} 张；精确哈希重叠 0，来源家族重叠 0。\n"
            f"- 类别计数：{json.dumps(summary['category_counts'], ensure_ascii=False)}。\n"
            f"- 类别缺口：{json.dumps(summary['category_gaps_to_100_target'], ensure_ascii=False)}。\n"
            f"- Caption 与触发词合规：{summary['caption_trigger_compliance']}；训练 caption 三项评分通过 {summary['caption_score_2_train']}。\n\n"
            "许可状态保留为 `internal_eval_only` / `license_cleared=false`。用户已说明版权由其后续人工处理；因此本候选版不可解释为公开发布已获授权的数据集。\n",
            encoding="utf-8",
        )
        (staging / "README.md").write_text(
            "# Doro LoRA V1 R2 candidate\n\n"
            "候选数据版本，尚未冻结。`images/train/` 仅含模型复核通过项；`review_sources/` 保存获批复制的 52+18 条原始字节副本。\n"
            "所有写入均在新目录完成，脚本拒绝覆盖；没有 dataset.toml 或训练启动入口。\n",
            encoding="utf-8",
        )
        staging.rename(output)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
