"""中文可读 Prompt Preview（只读旁路，不参与生成）。

数据流：PromptBuilder / Snapshot 结构化命中 → 本模块 → UI。
禁止反向写入 Final Prompt / Snapshot / 生成请求。
"""

from __future__ import annotations

from dataclasses import dataclass, field

from dorofill.prompt_types import NormalizedHit

# 类别展示顺序与中文标题
CATEGORY_ORDER: tuple[str, ...] = (
    "character",
    "scene",
    "activity",
    "expression",
    "composition",
    "morphology",
)

CATEGORY_TITLES_ZH: dict[str, str] = {
    "character": "角色",
    "scene": "场景",
    "activity": "动作",
    "expression": "表情",
    "composition": "构图",
    "morphology": "形态",
}

# 英文 tag → 展示分类（键为实际发出的英文 tags，不回查 _PHRASE_MAP）
PROMPT_TAG_PRESENTATION: dict[str, dict[str, str]] = {
    "office interior": {"category": "scene", "label_zh": "办公室"},
    "office": {"category": "scene", "label_zh": "办公室"},
    "workplace": {"category": "scene", "label_zh": "职场"},
    "office desk": {"category": "scene", "label_zh": "办公桌"},
    "computer monitor": {"category": "scene", "label_zh": "电脑显示器"},
    "computer": {"category": "scene", "label_zh": "电脑"},
    "sitting at a desk": {"category": "scene", "label_zh": "坐在桌前"},
    "sitting at a computer": {"category": "scene", "label_zh": "坐在电脑前"},
    "grass field": {"category": "scene", "label_zh": "草地"},
    "secretly slacking off at work": {
        "category": "activity",
        "label_zh": "偷偷摸鱼",
    },
    "slacking off at work": {"category": "activity", "label_zh": "摸鱼"},
    "slacking off in a meeting": {"category": "activity", "label_zh": "开会摸鱼"},
    "working at a computer": {"category": "activity", "label_zh": "使用电脑工作"},
    "working overtime": {"category": "activity", "label_zh": "加班"},
    "working": {"category": "activity", "label_zh": "办公"},
    "working in an office": {"category": "activity", "label_zh": "上班"},
    "rolling on the ground": {"category": "activity", "label_zh": "打滚"},
    "eating food": {"category": "activity", "label_zh": "吃饭"},
    "sleeping": {"category": "activity", "label_zh": "睡觉"},
    "dancing": {"category": "activity", "label_zh": "跳舞"},
    "attending a meeting": {"category": "activity", "label_zh": "开会"},
    "in a meeting": {"category": "activity", "label_zh": "在开会"},
    "feeling happy": {"category": "expression", "label_zh": "开心"},
    "feeling sad": {"category": "expression", "label_zh": "难过"},
    "feeling angry": {"category": "expression", "label_zh": "生气"},
    "feeling speechless": {"category": "expression", "label_zh": "无语"},
    "feeling scared": {"category": "expression", "label_zh": "害怕"},
    # 构图/形态（四足、非人形、全身等）不得写死于此：由角色
    # prompt.presentation_labels_zh 可选配置提供，未适配角色不继承。
}

NOTICE_MANUAL_EDIT_ZH = (
    "提示词已被手动修改。中文摘要仅展示系统可识别部分，"
    "实际生成内容请展开查看模型实际提示词。"
)

FALLBACK_SUMMARY_ZH = "中文摘要暂时不可用，请展开查看模型实际提示词。"

EMPTY_SUMMARY_ZH = "点击「预览提示词」后显示画面摘要。"
EMPTY_TAGS_ZH: dict[str, list[str]] = {
    key: [] for key in CATEGORY_ORDER
}


@dataclass(frozen=True)
class PromptPresentation:
    summary_zh: str
    tags_zh: dict[str, list[str]] = field(default_factory=dict)
    notice_zh: str | None = None


def _tag_present(haystack: str, tag: str) -> bool:
    """已知 tag 字符串是否仍出现在 Final 中（存在性过滤，非逗号分类）。"""
    return bool(tag) and tag.casefold() in (haystack or "").casefold()


def _append_unique(dest: list[str], label: str) -> None:
    if label and label not in dest:
        dest.append(label)


def build_prompt_tags_zh(
    *,
    display_name: str = "",
    final_positive: str = "",
    matched_hits: tuple[NormalizedHit, ...] = (),
    template_tags: tuple[str, ...] = (),
    emotion_key: str | None = None,
    action_key: str | None = None,
    appearance_labels: tuple[tuple[str, str], ...] = (),
    presentation_labels: tuple[tuple[str, str, str], ...] = (),
) -> dict[str, list[str]]:
    """按类别生成中文标签（顺序稳定、去重）。

    - ``appearance_labels``: (match, label_zh) → character，来自角色配置
    - ``presentation_labels``: (match, category, label_zh) → 角色可选构图/形态等
    - ``template_tags``: 仅作兼容保留；角色专属构图/形态以 presentation_labels 为准
    - 未配置专属标签时，不继承四足 / 非人形 / 粉色毛簇等约束
    """
    tags: dict[str, list[str]] = {key: [] for key in CATEGORY_ORDER}
    positive = final_positive or ""

    if display_name:
        _append_unique(tags["character"], display_name)
    for fragment, label_zh in appearance_labels:
        if _tag_present(positive, fragment):
            _append_unique(tags["character"], label_zh)

    for match, category, label_zh in presentation_labels:
        if category not in tags:
            continue
        if _tag_present(positive, match):
            _append_unique(tags[category], label_zh)

    for hit in matched_hits:
        for en_tag in hit.en_tags:
            meta = PROMPT_TAG_PRESENTATION.get(en_tag)
            if meta is None:
                continue
            if not _tag_present(positive, en_tag):
                continue
            category = meta["category"]
            if category not in tags:
                continue
            _append_unique(tags[category], meta["label_zh"])

    if emotion_key and str(emotion_key).strip():
        _append_unique(tags["expression"], str(emotion_key).strip())

    if action_key and str(action_key).strip():
        _append_unique(tags["activity"], str(action_key).strip())

    # 兼容：仅当通用词典仍认识该 template tag 时补充（不含角色专属形态）
    for en_tag in template_tags:
        meta = PROMPT_TAG_PRESENTATION.get(en_tag)
        if meta is None:
            continue
        if not _tag_present(positive, en_tag):
            continue
        category = meta["category"]
        if category not in tags:
            continue
        _append_unique(tags[category], meta["label_zh"])

    return tags


# 场景标签在摘要中的语义角色（仅影响拼句，不改 tags_zh）
_SCENE_ENVIRONMENTS = frozenset(
    {
        "办公室",
        "公司",
        "职场",
        "草地",
        "室内",
    }
)
_SCENE_FURNITURE = frozenset(
    {
        "办公桌",
        "桌前",
        "坐在桌前",
    }
)
_SCENE_EQUIPMENT = frozenset(
    {
        "电脑",
        "电脑显示器",
        "坐在电脑前",
    }
)


def _phrase_environment(label: str) -> str:
    if label == "草地":
        return "在草地上"
    if label in {"办公室", "公司"} or label.endswith("室"):
        return f"位于{label}内"
    if label == "职场":
        return "位于职场"
    return f"位于{label}"


def _phrase_furniture(label: str) -> str:
    if label.endswith("前"):
        return f"在{label}" if not label.startswith("在") else label
    return f"在{label}前"


def _phrase_equipment(label: str) -> str:
    if label.startswith("坐在"):
        return label
    return f"面前有{label}"


def _classify_scene_labels(
    scenes: list[str],
) -> tuple[list[str], list[str], list[str], list[str]]:
    """拆成环境 / 家具 / 设备 / 其余（其余仍避免套用「位于」）。"""
    environments: list[str] = []
    furniture: list[str] = []
    equipment: list[str] = []
    other: list[str] = []
    for label in scenes:
        if label in _SCENE_ENVIRONMENTS:
            environments.append(label)
        elif label in _SCENE_FURNITURE:
            furniture.append(label)
        elif label in _SCENE_EQUIPMENT:
            equipment.append(label)
        else:
            other.append(label)
    return environments, furniture, equipment, other


def build_prompt_summary_zh(
    *,
    display_name: str = "",
    tags_zh: dict[str, list[str]] | None = None,
) -> str:
    """根据分类标签生成自然语言中文摘要（非逐词英译）。"""
    tags = tags_zh or {}
    name = display_name or "角色"
    scenes = list(tags.get("scene") or [])
    activities = list(tags.get("activity") or [])
    expressions = list(tags.get("expression") or [])
    compositions = list(tags.get("composition") or [])
    morphologies = list(tags.get("morphology") or [])

    if not any((scenes, activities, expressions, compositions, morphologies)):
        return f"{name} 的画面摘要暂无足够识别信息。"

    environments, furniture, equipment, other_scenes = _classify_scene_labels(
        scenes
    )
    clause_bits: list[str] = []

    # 主语 + 环境容器
    if environments:
        clause_bits.append(f"{name} {_phrase_environment(environments[0])}")
        for env in environments[1:]:
            clause_bits.append(_phrase_environment(env))
    else:
        clause_bits.append(name)

    for label in furniture:
        clause_bits.append(_phrase_furniture(label))
    for label in equipment:
        clause_bits.append(_phrase_equipment(label))
    for label in other_scenes:
        # 未知场景词：用「处于…环境」避免「位于电脑/办公桌」类硬套
        clause_bits.append(f"处于{label}环境")

    if activities:
        act = activities[0]
        if act.startswith("正在"):
            clause_bits.append(act)
        else:
            clause_bits.append(f"正在{act}")

    if expressions:
        expr = expressions[0]
        clause_bits.append(
            expr if expr.endswith("表情") else f"表情{expr}"
        )

    sentence = "，".join(clause_bits)
    if not sentence.endswith("。"):
        sentence += "。"

    tail_parts: list[str] = []
    if compositions:
        tail_parts.append(f"画面采用{'、'.join(compositions)}构图")
    morph_core = [m for m in morphologies if m != "非人形"]
    if morph_core and "非人形" in morphologies:
        tail_parts.append(
            f"并强调{'、'.join(morph_core)}、非人形角色结构"
        )
    elif morph_core:
        tail_parts.append(f"并强调{'、'.join(morph_core)}角色结构")
    elif "非人形" in morphologies:
        tail_parts.append("并强调非人形角色结构")

    if tail_parts:
        if len(tail_parts) == 1:
            sentence += tail_parts[0]
        else:
            sentence += tail_parts[0] + "，" + tail_parts[1]
        if not sentence.endswith("。"):
            sentence += "。"

    return sentence


def build_prompt_presentation(
    *,
    display_name: str = "",
    final_positive: str = "",
    final_negative: str = "",
    snapshot_positive: str | None = None,
    snapshot_negative: str | None = None,
    matched_hits: tuple[NormalizedHit, ...] = (),
    template_tags: tuple[str, ...] = (),
    emotion_key: str | None = None,
    action_key: str | None = None,
    appearance_labels: tuple[tuple[str, str], ...] = (),
    presentation_labels: tuple[tuple[str, str, str], ...] = (),
    has_preview: bool = True,
) -> PromptPresentation:
    """组装中文画面摘要与分类标签。纯函数：不吞异常。"""
    if not has_preview:
        return PromptPresentation(
            summary_zh=EMPTY_SUMMARY_ZH,
            tags_zh={key: [] for key in CATEGORY_ORDER},
            notice_zh=None,
        )

    tags_zh = build_prompt_tags_zh(
        display_name=display_name,
        final_positive=final_positive,
        matched_hits=matched_hits,
        template_tags=template_tags,
        emotion_key=emotion_key,
        action_key=action_key,
        appearance_labels=appearance_labels,
        presentation_labels=presentation_labels,
    )
    summary_zh = build_prompt_summary_zh(
        display_name=display_name,
        tags_zh=tags_zh,
    )

    notice_zh: str | None = None
    if snapshot_positive is not None and snapshot_negative is not None:
        if (final_positive or "") != (snapshot_positive or "") or (
            final_negative or ""
        ) != (snapshot_negative or ""):
            notice_zh = NOTICE_MANUAL_EDIT_ZH
            summary_zh = f"{NOTICE_MANUAL_EDIT_ZH}\n\n{summary_zh}"

    return PromptPresentation(
        summary_zh=summary_zh,
        tags_zh=tags_zh,
        notice_zh=notice_zh,
    )


def fallback_presentation(*, message: str = FALLBACK_SUMMARY_ZH) -> PromptPresentation:
    """UI 边界降级结果。"""
    return PromptPresentation(
        summary_zh=message,
        tags_zh={key: [] for key in CATEGORY_ORDER},
        notice_zh=message,
    )


def format_prompt_tags_markdown(tags_zh: dict[str, list[str]]) -> str:
    """识别结果 Markdown。"""
    lines: list[str] = ["### 识别结果", ""]
    has_any = False
    for key in CATEGORY_ORDER:
        labels = tags_zh.get(key) or []
        title = CATEGORY_TITLES_ZH.get(key, key)
        if labels:
            has_any = True
            lines.append(f"**{title}：**")
            lines.append("、".join(labels))
            lines.append("")
        else:
            lines.append(f"**{title}：**")
            lines.append("—")
            lines.append("")
    if not has_any:
        return "### 识别结果\n\n暂无识别结果。"
    return "\n".join(lines).rstrip() + "\n"


def format_prompt_summary_markdown(
    presentation: PromptPresentation,
) -> str:
    """画面预览 Markdown。"""
    body = presentation.summary_zh or FALLBACK_SUMMARY_ZH
    return f"### 画面预览\n\n{body}\n"
