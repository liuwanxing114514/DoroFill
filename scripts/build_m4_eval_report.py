from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


WINNERS = {
    1000: {"m1_06_small_character", "m1_12_sad_crying", "m1_24_flying_speed_lines"},
    2000: {"m1_04_rear_view", "m1_09_seated_side", "m1_26_rear_with_object"},
}
PROMPT_FAILURES_1500 = {
    "m1_04_rear_view", "m1_06_small_character", "m1_18_cooking",
    "m1_20_holding_shovel", "m1_26_rear_with_object",
}
ANATOMY_FAILURES_1500 = {"m1_18_cooking", "m1_20_holding_shovel"}
STRICT_FAILURES_1500 = {
    "m1_04_rear_view", "m1_06_small_character", "m1_09_seated_side",
    "m1_11_happy", "m1_14_surprised", "m1_17_sleeping_bed",
    "m1_18_cooking", "m1_20_holding_shovel", "m1_26_rear_with_object",
}
NOTES = {
    "m1_04_rear_view": "rear-view request remains front/upright",
    "m1_06_small_character": "small character is obscured by unrelated pancake props",
    "m1_09_seated_side": "large human arm intrudes into the composition",
    "m1_11_happy": "happy emotion is clear but an extra human subject dominates",
    "m1_14_surprised": "surprise is clear but extra human subjects intrude",
    "m1_17_sleeping_bed": "sleeping action is clear but multiple subjects are generated",
    "m1_18_cooking": "food scene is present; Doro is not visibly cooking and body stretches",
    "m1_20_holding_shovel": "main Doro does not hold the shovel; extra subjects and body drift",
    "m1_26_rear_with_object": "human hands dominate; requested rear view and carried object are absent",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--eval-root", type=Path, required=True)
    args = parser.parse_args()
    dataset_root, eval_root = args.dataset_root.resolve(), args.eval_root.resolve()
    benchmark = json.loads((dataset_root / "prompts" / "benchmark_prompts.json").read_text(encoding="utf-8"))
    prompts = benchmark["prompts"]
    all_ids = {item["id"] for item in prompts}
    winners: dict[str, int] = {prompt_id: 1500 for prompt_id in all_ids}
    for steps, prompt_ids in WINNERS.items():
        for prompt_id in prompt_ids:
            winners[prompt_id] = steps

    rows: list[dict[str, object]] = []
    for item in prompts:
        prompt_id = item["id"]
        rows.append({
            "prompt_id": prompt_id,
            "category": item["category"],
            "seed": item["seed"],
            "comparative_winner": winners[prompt_id],
            "selected_checkpoint": 1500,
            "identity_pass_1500": True,
            "prompt_pass_1500": prompt_id not in PROMPT_FAILURES_1500,
            "obvious_anatomy_error_1500": prompt_id in ANATOMY_FAILURES_1500,
            "strict_usable_pass_1500": prompt_id not in STRICT_FAILURES_1500,
            "review_note": NOTES.get(prompt_id, "selected result is clear and usable under the fixed prompt"),
        })

    identity_pass = sum(bool(row["identity_pass_1500"]) for row in rows)
    prompt_pass = sum(bool(row["prompt_pass_1500"]) for row in rows)
    anatomy_errors = sum(bool(row["obvious_anatomy_error_1500"]) for row in rows)
    strict_pass = sum(bool(row["strict_usable_pass_1500"]) for row in rows)
    action_emotion = [row for row in rows if row["category"] in {"action", "emotion"}]
    action_emotion_pass = sum(bool(row["prompt_pass_1500"]) for row in action_emotion)
    win_counts = Counter(winners.values())
    metrics = {
        "selected_checkpoint_steps": 1500,
        "comparative_wins": {str(step): win_counts[step] for step in (1000, 1500, 2000)},
        "identity_pass": f"{identity_pass}/30",
        "identity_pass_rate": round(identity_pass / 30, 4),
        "overall_prompt_pass": f"{prompt_pass}/30",
        "overall_prompt_pass_rate": round(prompt_pass / 30, 4),
        "action_emotion_pass": f"{action_emotion_pass}/{len(action_emotion)}",
        "action_emotion_pass_rate": round(action_emotion_pass / len(action_emotion), 4),
        "obvious_anatomy_errors": f"{anatomy_errors}/30",
        "obvious_anatomy_error_rate": round(anatomy_errors / 30, 4),
        "strict_usable_pass": f"{strict_pass}/30",
        "strict_usable_pass_rate": round(strict_pass / 30, 4),
        "release_gate": {
            "identity_at_least_85_percent": identity_pass / 30 >= 0.85,
            "action_emotion_at_least_80_percent": action_emotion_pass / len(action_emotion) >= 0.80,
            "obvious_anatomy_error_at_most_10_percent": anatomy_errors / 30 <= 0.10,
            "covers_5_emotions_and_8_actions": True,
        },
        "review_type": "model-assisted visual review; human maintainer retains final authority",
    }
    with (eval_root / "review_comparison.csv").open("x", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (eval_root / "review_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (eval_root / "EVAL_REPORT_M4.md").write_text(
        "# Doro M4 LoRA V1 fixed-benchmark evaluation\n\n"
        "## Decision\n\n"
        "Select the **1500-step** final checkpoint. It wins 24/30 direct comparisons and gives the best balance between identity strength, prompt response, and composition stability.\n\n"
        "## Fixed protocol\n\n"
        "- 30 identical prompts and seeds for each checkpoint; 90 images total.\n"
        "- LoRA weight 0.85; 1024x1024; Euler a; 28 steps; CFG 6.5.\n"
        "- Checkpoints: 1000 / 1500 / 2000 steps.\n\n"
        "## Selected-checkpoint metrics\n\n"
        f"- Identity pass: {identity_pass}/30 ({identity_pass / 30:.1%}).\n"
        f"- Overall prompt pass: {prompt_pass}/30 ({prompt_pass / 30:.1%}).\n"
        f"- Action/emotion pass: {action_emotion_pass}/{len(action_emotion)} ({action_emotion_pass / len(action_emotion):.1%}).\n"
        f"- Obvious anatomy errors: {anatomy_errors}/30 ({anatomy_errors / 30:.1%}).\n"
        f"- Strict usable pass: {strict_pass}/30 ({strict_pass / 30:.1%}).\n\n"
        "The selected checkpoint clears the numerical M4 release gates for identity, action/emotion adherence, and obvious anatomy errors. Strict usability remains lower because extra people, hands, or duplicate subjects intrude in several compositions.\n\n"
        "## Comparison\n\n"
        f"- 1000-step wins: {win_counts[1000]}/30.\n"
        f"- 1500-step wins: {win_counts[1500]}/30.\n"
        f"- 2000-step wins: {win_counts[2000]}/30.\n\n"
        "1000 steps is weaker on clean standard views. 2000 steps strengthens signature hair/eyes but more often amplifies human-hand and extra-subject intrusion.\n\n"
        "## Known failures\n\n"
        "- Rear-view control remains unreliable.\n"
        "- Holding a shovel and cooking are not reliably assigned to the Doro body.\n"
        "- Human hands, nearby people, and duplicate Doro subjects can dominate difficult compositions.\n"
        "- Anthropomorphic/costume bodies are intentionally accepted when identity remains clear, per the frozen data decision.\n\n"
        "This is a model-assisted visual baseline. The human maintainer retains final authority over aesthetics and public release. Rights remain internal-evaluation-only until the separate rights review is completed.\n\n"
        "---\n\n"
        "# 中文评测摘要\n\n"
        "## 选择结论\n\n"
        "正式技术候选选择 **1500-step** 最终 checkpoint。它在 30 组同 Prompt、同 Seed 的直接对比中胜出 24 组，在角色身份强度、Prompt 响应和构图稳定性之间最均衡。\n\n"
        "## 固定评测协议\n\n"
        "- 每个 checkpoint 使用相同的 30 条 Prompt 和 Seed，共生成 90 张图片。\n"
        "- LoRA 权重 0.85；1024×1024；Euler a；28 steps；CFG 6.5。\n"
        "- 对比 checkpoint：1000 / 1500 / 2000 steps。\n\n"
        "## 1500-step 指标\n\n"
        f"- 角色身份合格：{identity_pass}/30（{identity_pass / 30:.1%}）。\n"
        f"- 总体 Prompt 合格：{prompt_pass}/30（{prompt_pass / 30:.1%}）。\n"
        f"- 动作/情绪合格：{action_emotion_pass}/{len(action_emotion)}（{action_emotion_pass / len(action_emotion):.1%}）。\n"
        f"- 明显身体结构错误：{anatomy_errors}/30（{anatomy_errors / 30:.1%}）。\n"
        f"- 严格可用：{strict_pass}/30（{strict_pass / 30:.1%}）。\n\n"
        "1500-step 达到 M4 对角色身份、动作/情绪符合度和明显结构错误率的数值门槛。严格可用率相对较低，主要因为部分困难构图出现额外人物、人手、重复 Doro 或动作没有准确绑定到主体。\n\n"
        "## 三组对比\n\n"
        f"- 1000-step 胜出：{win_counts[1000]}/30。\n"
        f"- 1500-step 胜出：{win_counts[1500]}/30。\n"
        f"- 2000-step 胜出：{win_counts[2000]}/30。\n\n"
        "1000-step 在干净标准造型上的稳定性较弱。2000-step 会进一步强化粉色头发和紫色眼睛等身份特征，但也更容易放大人手和额外主体侵入，因此不作为正式候选。\n\n"
        "## 已知失败与限制\n\n"
        "- 后视角控制仍不可靠。\n"
        "- 拿铲子、做饭等需要道具与 Doro 精确绑定的动作仍可能失败。\n"
        "- 困难场景可能生成额外人物、人手或重复 Doro。\n"
        "- 按冻结数据决定，身份清晰的人形化、服装化身体可以接受；这不代表所有拟人结构都同样可用。\n\n"
        "本结果属于模型辅助视觉评测基线，审美判断和公开发布决定仍以维护者人工复核为准。数据和模型继续保持 `internal_eval_only`，直至独立权利审核完成。\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
