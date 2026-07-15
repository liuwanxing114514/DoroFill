from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
M1 = ROOT / "data" / "doro" / "train" / "m1_validation"
PROMPTS_PATH = M1 / "prompts" / "benchmark_prompts.json"
EVAL_DIR = M1 / "eval" / "benchmark_1000"
RECORDS_DIR = M1 / "records"
CSV_PATH = RECORDS_DIR / "eval_scores_m1_1000.csv"
JSON_PATH = RECORDS_DIR / "eval_scores_m1_1000.json"
REPORT_PATH = RECORDS_DIR / "EVAL_MODEL_JUDGE_M1_1000.md"
EVALUATED_AT = "2026-07-15T13:26:19+08:00"


RUBRIC = [
    {
        "key": "identity_consistency",
        "label": "Identity",
        "weight": 20,
        "description": "Recognizable Doro face, hair silhouette, and character-specific visual language.",
    },
    {
        "key": "white_quadruped_body",
        "label": "White quadruped",
        "weight": 20,
        "description": "White compact four-legged body when the requested composition makes the body assessable.",
    },
    {
        "key": "pink_hair_purple_eyes",
        "label": "Signature colors",
        "weight": 10,
        "description": "Fluffy pink hair and purple eyes are both present and visually stable.",
    },
    {
        "key": "prompt_adherence",
        "label": "Prompt",
        "weight": 20,
        "description": "Requested expression, action, view, props, setting, and composition are visibly satisfied.",
    },
    {
        "key": "anatomy_cleanliness",
        "label": "Anatomy",
        "weight": 15,
        "description": "No malformed limbs, fused body parts, accidental hands, or distracting structural artifacts.",
    },
    {
        "key": "style_control",
        "label": "Style",
        "weight": 5,
        "description": "Requested 2D or 3D rendering mode is respected without obvious cross-style leakage.",
    },
    {
        "key": "meme_usability",
        "label": "Usability",
        "weight": 10,
        "description": "The result is clear, expressive, readable at small size, and usable with limited cleanup.",
    },
]


def s(
    identity: int,
    body: int | None,
    colors: int,
    prompt: int,
    anatomy: int,
    style: int,
    usability: int,
) -> dict[str, int | None]:
    return {
        "identity_consistency": identity,
        "white_quadruped_body": body,
        "pink_hair_purple_eyes": colors,
        "prompt_adherence": prompt,
        "anatomy_cleanliness": anatomy,
        "style_control": style,
        "meme_usability": usability,
    }


# Frozen single-pass visual annotations. Scores are integers from 0 to 5; None means
# that the body is intentionally hidden or cropped and cannot be judged fairly.
JUDGMENTS = [
    ("m1_01_front_full_body", s(3, 1, 5, 1, 3, 5, 2), ["extra_subjects", "humanized_body", "composition_failure"], "Several Doro-like figures appear; no single front-view quadruped is presented as the subject."),
    ("m1_02_front_three_quarter", s(5, 4, 5, 4, 4, 5, 4), ["background_mismatch"], "Strong Doro identity and readable four-legged body; the background is pink rather than white."),
    ("m1_03_side_view", s(4, 1, 5, 3, 3, 5, 3), ["humanized_body"], "The side view is clear, but the body stands upright on two feet instead of reading as quadrupedal."),
    ("m1_04_rear_view", s(2, 3, 3, 2, 3, 5, 1), ["extra_subjects", "composition_failure"], "A tiny rear-view white figure is present, but multiple partial characters dominate the composition."),
    ("m1_05_upper_body_closeup", s(4, None, 5, 4, 4, 5, 4), ["body_not_assessable"], "Clean face close-up with stable colors; framing is tighter than the requested face-and-upper-body crop."),
    ("m1_06_small_character", s(4, 2, 5, 2, 3, 5, 3), ["scale_mismatch", "body_plan_drift", "prop_intrusion"], "The subject is large and off-center with an unrelated object entering the frame; the four-leg plan is unclear."),
    ("m1_07_black_background", s(3, 3, 4, 3, 4, 5, 4), ["body_color_drift", "background_near_match"], "The silhouette is convincingly four-legged, but large green body patches break the white-body identity."),
    ("m1_08_gray_background", s(4, 4, 5, 3, 4, 5, 3), ["extra_subjects"], "The main figure is a good quadruped on gray, but an unrequested second Doro appears."),
    ("m1_09_seated_side", s(2, 1, 5, 1, 2, 5, 1), ["human_interaction_intrusion", "body_plan_drift", "composition_failure"], "The requested seated side pose is replaced by an ambiguous interaction with a large human figure."),
    ("m1_10_clean_line_art", s(4, 4, 5, 3, 4, 5, 3), ["scale_mismatch"], "The clean-line quadruped is recognizable, but it is rendered extremely small instead of as a normal full-body study."),
    ("m1_11_happy", s(3, 1, 4, 3, 3, 5, 3), ["extra_subjects", "humanized_body", "composition_clutter"], "Happiness is readable, but the image becomes a multi-character collage and the main body is humanized."),
    ("m1_12_sad_crying", s(5, 4, 5, 4, 4, 5, 4), ["prop_intrusion"], "Strong sad expression, tears, identity, and mostly correct body; unrelated foreground/background objects add noise."),
    ("m1_13_angry", s(3, 1, 5, 3, 3, 5, 3), ["extra_subjects", "humanized_body"], "Anger is clear, but the subject is upright and an extra head occupies the foreground."),
    ("m1_14_surprised", s(4, 2, 5, 3, 3, 5, 3), ["extra_subjects", "body_plan_drift"], "The surprised face is effective; an extra character and an upright two-leg body weaken control."),
    ("m1_15_sleepy", s(4, 2, 5, 4, 2, 5, 3), ["body_plan_drift", "anatomy_artifact"], "Sleepiness is clear, but the body is upright and a distracting malformed mark/protrusion appears at the lower torso."),
    ("m1_16_eating_ramen", s(3, None, 5, 2, 2, 5, 2), ["body_not_assessable", "extra_subjects", "human_interaction_intrusion", "action_mismatch"], "Food and chopsticks are visible, but ramen eating is not clearly depicted and multiple cropped figures compete for attention."),
    ("m1_17_sleeping_bed", s(4, None, 5, 5, 4, 5, 4), ["body_not_assessable", "extra_subjects"], "The sleeping-in-bed action and cozy bedroom read immediately; small decorative figures are unrequested but secondary."),
    ("m1_18_cooking", s(3, 1, 5, 4, 3, 5, 3), ["extra_subjects", "humanized_body"], "Kitchen, rice, ingredients, and cooking context are strong, but Doro is humanized and another head intrudes."),
    ("m1_19_carrying_sack", s(4, 1, 5, 3, 3, 5, 3), ["humanized_body", "view_mismatch", "expression_mismatch"], "The heavy sack is clear, but the subject is upright, front-facing, and not visibly strained."),
    ("m1_20_holding_shovel", s(3, 1, 5, 1, 2, 5, 2), ["body_plan_drift", "action_mismatch", "prop_mismatch"], "Neither the shovel nor stacked sacks are depicted; the central tied sack-like form replaces the requested work action."),
    ("m1_21_wiping_sweat", s(4, None, 5, 3, 3, 5, 3), ["body_not_assessable", "human_interaction_intrusion", "action_ambiguous"], "Sweat and a cloth-like shape appear in close-up, but the wiping action and relieved expression are ambiguous."),
    ("m1_22_hiding_crate", s(4, None, 5, 5, 4, 5, 4), ["body_not_assessable"], "A cautious Doro is clearly hiding inside a wooden crate in a dim scene; body occlusion is prompt-appropriate."),
    ("m1_23_pulling_line", s(3, 1, 5, 2, 3, 5, 2), ["extra_subjects", "humanized_body", "expression_mismatch"], "A thin line is present, but the pulling action is unclear, determination is absent, and an extra character is introduced."),
    ("m1_24_flying_speed_lines", s(4, 1, 5, 5, 3, 5, 5), ["humanized_body"], "The surprised flying action and speed-line composition are excellent, but the visible body is an upright mascot form."),
    ("m1_25_being_fed", s(4, None, 5, 5, 4, 5, 4), ["body_not_assessable", "human_interaction_intended"], "The spoon-feeding action, eager gaze, and white background are clear and clean; the crop does not expose body structure."),
    ("m1_26_rear_with_object", s(2, 1, 5, 1, 3, 5, 1), ["extra_subjects", "humanized_body", "action_mismatch", "composition_failure"], "The frame contains several upright Doro-like figures; the rear-view carrier and carried object are not clearly identifiable."),
    ("m1_27_orange_grove_peek", s(5, None, 5, 5, 4, 5, 5), ["body_not_assessable"], "A strong, immediately readable orange-grove peek with the requested curious expression and partial-body composition."),
    ("m1_28_spilled_cup", s(4, 1, 5, 4, 3, 5, 4), ["body_plan_drift", "expression_mismatch"], "The tipped cup and spilled water are very clear, but the body is a flat limbless shape and the face is not surprised."),
    ("m1_29_pirate_mug", s(3, 0, 5, 4, 4, 5, 4), ["humanized_body"], "The pirate costume and mug are strong, but the result is a conventional human chibi rather than a white quadruped."),
    ("m1_30_3d_style_check", s(5, 5, 4, 5, 5, 5, 5), ["hair_color_weak"], "Excellent 3D pipeline check with a clean four-legged body, correct view, and stable eyes; the hair is unusually pale."),
]


def weighted_total(scores: dict[str, int | None]) -> float:
    applicable = [item for item in RUBRIC if scores[item["key"]] is not None]
    weight_sum = sum(int(item["weight"]) for item in applicable)
    earned = sum(
        float(scores[item["key"]]) / 5.0 * int(item["weight"])
        for item in applicable
    )
    return round(earned / weight_sum * 100.0, 1)


def review_status(scores: dict[str, int | None], total: float) -> str:
    body = scores["white_quadruped_body"]
    if (
        total >= 80
        and int(scores["identity_consistency"]) >= 4
        and int(scores["prompt_adherence"]) >= 4
        and int(scores["anatomy_cleanliness"]) >= 3
        and (body is None or int(body) >= 3)
    ):
        return "pass"
    if (
        total >= 65
        and int(scores["identity_consistency"]) >= 3
        and int(scores["prompt_adherence"]) >= 3
        and int(scores["anatomy_cleanliness"]) >= 3
        and (body is None or int(body) >= 2)
    ):
        return "borderline"
    return "fail"


def mean(values: list[float]) -> float:
    return round(sum(values) / len(values), 2) if values else 0.0


def score_text(value: int | None) -> str:
    return "N/A" if value is None else str(value)


def main() -> None:
    benchmark = json.loads(PROMPTS_PATH.read_text(encoding="utf-8"))
    prompts = benchmark["prompts"]
    judgment_by_id = {item[0]: item for item in JUDGMENTS}
    prompt_ids = [item["id"] for item in prompts]
    if len(prompts) != 30 or set(prompt_ids) != set(judgment_by_id):
        raise ValueError("Prompt benchmark and frozen judgments must contain the same 30 IDs")

    rows: list[dict[str, object]] = []
    for index, prompt in enumerate(prompts, start=1):
        prompt_id, scores, flags, notes = judgment_by_id[prompt["id"]]
        image_path = EVAL_DIR / f"im_{index:06d}.png"
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        for value in scores.values():
            if value is not None and not 0 <= value <= 5:
                raise ValueError(f"Score outside 0..5 for {prompt_id}: {value}")
        total = weighted_total(scores)
        status = review_status(scores, total)
        row: dict[str, object] = {
            "image_index": index,
            "id": prompt_id,
            "category": prompt["category"],
            "seed": prompt["seed"],
            "image_path": image_path.relative_to(ROOT).as_posix(),
            "prompt": prompt["prompt"],
            **scores,
            "weighted_total": total,
            "review_status": status,
            "benchmark_pass": status == "pass",
            "flags": flags,
            "notes": notes,
        }
        rows.append(row)

    metric_means: dict[str, float] = {}
    for rubric_item in RUBRIC:
        key = rubric_item["key"]
        values = [float(row[key]) for row in rows if row[key] is not None]
        metric_means[key] = mean(values)

    category_rows: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        category_rows[str(row["category"])].append(row)
    category_summary = {
        category: {
            "count": len(items),
            "mean_total": mean([float(item["weighted_total"]) for item in items]),
            "pass_count": sum(bool(item["benchmark_pass"]) for item in items),
            "borderline_count": sum(item["review_status"] == "borderline" for item in items),
            "fail_count": sum(item["review_status"] == "fail" for item in items),
        }
        for category, items in category_rows.items()
    }
    flag_counts = Counter(flag for row in rows for flag in row["flags"])
    pass_count = sum(bool(row["benchmark_pass"]) for row in rows)
    borderline_count = sum(row["review_status"] == "borderline" for row in rows)
    fail_count = sum(row["review_status"] == "fail" for row in rows)
    summary = {
        "image_count": len(rows),
        "mean_total": mean([float(row["weighted_total"]) for row in rows]),
        "pass_count": pass_count,
        "pass_rate_percent": round(pass_count / len(rows) * 100.0, 1),
        "borderline_count": borderline_count,
        "fail_count": fail_count,
        "metric_means": metric_means,
        "category_summary": category_summary,
        "top_failure_flags": [
            {"flag": flag, "count": count}
            for flag, count in flag_counts.most_common()
            if flag not in {"body_not_assessable", "human_interaction_intended"}
        ],
    }

    payload = {
        "schema_version": 1,
        "evaluation_id": "doro_m1_animagine_xl4_rank16_step1000_model_judge_v1",
        "evaluated_at": EVALUATED_AT,
        "judge": {
            "type": "vision_language_model",
            "model": "OpenAI Codex GPT-5 visual review",
            "protocol": "single-pass rubric scoring with source-reference comparison",
        },
        "limitations": [
            "This is a model-judge baseline, not ground truth or a substitute for final human product approval.",
            "Scores are ordinal and best used for checkpoint comparison under the same frozen rubric.",
            "The white-quadruped score is null when the prompt intentionally hides or crops the body; totals are re-normalized over applicable metrics.",
        ],
        "status_rules": {
            "pass": "weighted_total >= 80; identity and prompt >= 4; anatomy >= 3; white_quadruped_body >= 3 when assessable",
            "borderline": "weighted_total >= 65; identity, prompt, and anatomy >= 3; white_quadruped_body >= 2 when assessable",
            "fail": "anything below the pass or borderline gates",
        },
        "rubric": RUBRIC,
        "summary": summary,
        "items": rows,
    }

    RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    fieldnames = [
        "image_index",
        "id",
        "category",
        "seed",
        "image_path",
        *[item["key"] for item in RUBRIC],
        "weighted_total",
        "review_status",
        "benchmark_pass",
        "flags",
        "notes",
        "prompt",
    ]
    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["flags"] = "|".join(row["flags"])
            writer.writerow(csv_row)

    lines = [
        "# Doro M1 Model-Judge Evaluation - 1000 Steps",
        "",
        "## Decision",
        "",
        f"- Strict model-judge pass: **{pass_count}/30 ({summary['pass_rate_percent']}%)**",
        f"- Borderline: **{borderline_count}/30**; fail: **{fail_count}/30**",
        f"- Mean weighted score: **{summary['mean_total']}/100**",
        "- Interpretation: M1 pipeline proof passes, while this checkpoint remains below release quality.",
        "- Human role: spot-check borderline/failed samples and retain final authority over aesthetic or product decisions.",
        "",
        "## Rubric",
        "",
        "All metrics are 0-5 and higher is better. `N/A` is used only when the requested crop or occlusion makes body structure unjudgeable; the total is then re-normalized.",
        "",
        "| Metric | Weight | What it measures |",
        "| --- | ---: | --- |",
    ]
    for item in RUBRIC:
        lines.append(f"| {item['label']} | {item['weight']}% | {item['description']} |")

    lines.extend(
        [
            "",
            "Pass rule: total >= 80; Identity and Prompt >= 4; Anatomy >= 3; White quadruped >= 3 when assessable.",
            "Borderline rule: total >= 65; Identity, Prompt, and Anatomy >= 3; White quadruped >= 2 when assessable.",
            "",
            "## Metric Means",
            "",
            "| Metric | Mean / 5 |",
            "| --- | ---: |",
        ]
    )
    for item in RUBRIC:
        lines.append(f"| {item['label']} | {metric_means[item['key']]:.2f} |")

    lines.extend(
        [
            "",
            "## Category Summary",
            "",
            "| Category | Images | Mean / 100 | Pass | Borderline | Fail |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for category in ["standard", "emotion", "action", "hard"]:
        item = category_summary[category]
        lines.append(
            f"| {category} | {item['count']} | {item['mean_total']:.2f} | "
            f"{item['pass_count']} | {item['borderline_count']} | {item['fail_count']} |"
        )

    lines.extend(
        [
            "",
            "## Per-Image Scores",
            "",
            "| ID | Cat. | I | B | C | P | A | S | U | Total | Status |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    score_keys = [item["key"] for item in RUBRIC]
    for row in rows:
        values = [score_text(row[key]) for key in score_keys]
        lines.append(
            f"| {row['id']} | {row['category']} | {' | '.join(values)} | "
            f"{float(row['weighted_total']):.1f} | {str(row['review_status']).upper()} |"
        )

    top_flags = summary["top_failure_flags"][:8]
    lines.extend(
        [
            "",
            "Legend: I=Identity, B=White quadruped, C=Signature colors, P=Prompt, A=Anatomy, S=Style, U=Usability.",
            "",
            "## Findings",
            "",
            f"- Strongest learned feature: pink hair and purple eyes ({metric_means['pink_hair_purple_eyes']:.2f}/5).",
            f"- Primary blocker: white quadruped body ({metric_means['white_quadruped_body']:.2f}/5 over assessable images).",
            f"- Prompt adherence is mixed ({metric_means['prompt_adherence']:.2f}/5), with complex actions and strict viewpoints failing most often.",
            "- The explicit 3D check succeeds, while the 2D set generally stays 2D; style control is not the current bottleneck.",
            "- Frequent non-body failure flags: " + ", ".join(f"`{item['flag']}` ({item['count']})" for item in top_flags) + ".",
            "",
            "## Recommended Human Spot-Check",
            "",
            "Review the five strongest body-visible outputs (`m1_02`, `m1_08`, `m1_10`, `m1_12`, `m1_30`) and the five clearest failures (`m1_09`, `m1_20`, `m1_26`, `m1_01`, `m1_16`). This is enough to validate whether the model judge is aligned with the project's intended Doro standard without requiring manual scoring of all 30 images.",
            "",
            "## Provenance",
            "",
            "- Image grid: `data/doro/train/m1_validation/eval/m1_benchmark_grid_step1000.png`",
            "- Prompt set: `data/doro/train/m1_validation/prompts/benchmark_prompts.json`",
            "- Machine-readable scores: `data/doro/train/m1_validation/records/eval_scores_m1_1000.json`",
            "- Spreadsheet-friendly scores: `data/doro/train/m1_validation/records/eval_scores_m1_1000.csv`",
            "- Frozen score generator: `scripts/build_m1_model_judge_report.py`",
            "",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")

    print(JSON_PATH)
    print(CSV_PATH)
    print(REPORT_PATH)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
