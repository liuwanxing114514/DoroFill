"""Character Prompt Refinement 验收：固定案例 Final Prompt + 中文标签对比。

不强制真机出图；若本地 Diffusers 可用则可选生成（默认仅文本验收）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from dorofill.prompt import PromptBuilder  # noqa: E402
from dorofill.prompt_presentation import (  # noqa: E402
    build_prompt_presentation,
    format_prompt_summary_markdown,
    format_prompt_tags_markdown,
)
from dorofill.registry import CharacterRegistry  # noqa: E402

OUT = REPO / "logs" / "character_appearance_refinement"
CHARACTERS = REPO / "characters"
SEED = 42

CASES = (
    {
        "id": "grass_happy_roll",
        "user_input": "草地上开心地打滚",
        "emotion": "开心",
        "action": "打滚",
    },
    {
        "id": "office_slacking",
        "user_input": "办公室里偷偷摸鱼",
        "emotion": "开心",
        "action": "无指定动作",
    },
)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    reg = CharacterRegistry()
    reg.load(CHARACTERS)
    doro = reg.get("doro")
    appearance_labels = tuple(
        (item.match, item.label_zh) for item in doro.prompt.appearance_labels_zh
    )
    presentation_labels = tuple(
        (item.match, item.category, item.label_zh)
        for item in doro.prompt.presentation_labels_zh
    )

    report: dict = {
        "seed": SEED,
        "base_prompt": doro.prompt.base_prompt,
        "negative_prompt": doro.prompt.negative_prompt,
        "appearance_labels_zh": [
            {"match": a.match, "label_zh": a.label_zh}
            for a in doro.prompt.appearance_labels_zh
        ],
        "cases": [],
        "checks": {},
    }

    assert "fluffy pink hair" not in doro.prompt.base_prompt
    assert "pink hair tuft" in doro.prompt.base_prompt
    report["checks"]["no_fluffy_pink_hair"] = True
    report["checks"]["has_pink_hair_tuft"] = True

    for case in CASES:
        built = PromptBuilder.build(
            doro,
            user_input=case["user_input"],
            emotion=case["emotion"],
            action=case["action"],
        )
        presentation = build_prompt_presentation(
            display_name=doro.display_name,
            final_positive=built.positive,
            final_negative=built.negative,
            snapshot_positive=built.positive,
            snapshot_negative=built.negative,
            matched_hits=built.matched_hits,
            template_tags=built.template_tags,
            emotion_key=built.emotion_key,
            action_key=built.action_key,
            appearance_labels=appearance_labels,
            presentation_labels=presentation_labels,
        )
        entry = {
            "id": case["id"],
            "user_input": case["user_input"],
            "emotion": case["emotion"],
            "action": case["action"],
            "seed": SEED,
            "positive": built.positive,
            "negative": built.negative,
            "summary_zh": presentation.summary_zh,
            "tags_zh": presentation.tags_zh,
            "summary_md": format_prompt_summary_markdown(presentation),
            "tags_md": format_prompt_tags_markdown(presentation.tags_zh),
        }
        report["cases"].append(entry)
        (OUT / f"{case['id']}_positive.txt").write_text(
            built.positive, encoding="utf-8"
        )
        (OUT / f"{case['id']}_negative.txt").write_text(
            built.negative, encoding="utf-8"
        )
        (OUT / f"{case['id']}_summary.txt").write_text(
            presentation.summary_zh, encoding="utf-8"
        )

    office = next(c for c in report["cases"] if c["id"] == "office_slacking")
    assert "pink hair tuft" in office["positive"]
    assert "fluffy pink hair" not in office["positive"]
    assert "office interior" in office["positive"]
    assert "粉色毛簇" in office["tags_zh"]["character"]
    assert "粉色蓬松头发" not in office["tags_zh"]["character"]

    grass = next(c for c in report["cases"] if c["id"] == "grass_happy_roll")
    assert "pink hair tuft" in grass["positive"]
    assert "grass field" in grass["positive"]
    assert "rolling on the ground" in grass["positive"]

    (OUT / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    md = [
        "# Character Appearance Refinement Acceptance",
        "",
        f"- seed (documented): `{SEED}`",
        f"- base_prompt: `{doro.prompt.base_prompt}`",
        f"- no `fluffy pink hair`: yes",
        f"- appearance_labels_zh from character.json: yes",
        "",
        "## Cases",
        "",
    ]
    for c in report["cases"]:
        md.append(f"### {c['id']}")
        md.append("")
        md.append(f"- input: {c['user_input']}")
        md.append(f"- positive: `{c['positive']}`")
        md.append(f"- character tags: {', '.join(c['tags_zh'].get('character') or [])}")
        md.append(f"- summary: {c['summary_zh']}")
        md.append("")
    md.append("## Notes")
    md.append("")
    md.append(
        "- 真机出图对比需本地 Diffusers；本脚本固定输出 Final Prompt / 中文摘要供对照。"
    )
    md.append(
        "- 主观结论：英文外观由 human hair → pink hair tuft；中文标签由粉色蓬松头发 → 粉色毛簇。"
    )
    (OUT / "ACCEPTANCE.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Wrote {OUT / 'ACCEPTANCE.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
