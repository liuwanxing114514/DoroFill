"""中文自由输入 → 英文描述片段（规则词典，无外部翻译 API）。

预设情绪/动作仍由角色包 ``presets`` 映射；本模块只处理「正在____」自由文本。
纯英文（含常见标点）原样保留；含 CJK 时从左到右扫描：
最长短语优先 ``startswith``；未知 CJK 单字跳过（场景词不必在句首）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from dorofill.prompt_rules import merge_prompt_tags
from dorofill.prompt_types import NormalizedHit

# 常见斗图/表情意图短语（长词优先匹配）
_PHRASE_MAP: tuple[tuple[str, str], ...] = tuple(
    sorted(
        {
            "加班赶方案": "working overtime to finish a proposal",
            "加班": "working overtime",
            "赶方案": "rushing to finish a proposal",
            "赶工": "rushing a project",
            # 办公室场景（可视化元素优先，避免只剩抽象 at work）
            "在办公室里": "office interior, office desk, computer monitor",
            "办公室里": "office interior, office desk, computer monitor",
            "办公室": "office, office interior, workplace, office desk, computer monitor",
            "公司里": "office, office interior, workplace, office desk, computer monitor",
            "办公桌前": "office desk, sitting at a desk",
            "办公桌": "office desk, sitting at a desk",
            "桌前": "office desk, sitting at a desk",
            # 电脑工作（长词优先，避免与摸鱼互相误判）
            "坐在电脑前工作": "computer, computer monitor, working at a computer",
            "电脑前工作": "computer, computer monitor, working at a computer",
            "坐在电脑前": "computer, computer monitor, sitting at a computer",
            "对着电脑办公": "computer, computer monitor, working at a computer",
            "对着电脑工作": "computer, computer monitor, working at a computer",
            "对着电脑摸鱼": "computer, computer monitor, slacking off at work",
            "使用电脑工作": "computer, working at a computer",
            "用电脑工作": "computer, working at a computer",
            "电脑前": "computer, computer monitor",
            "用电脑": "computer, computer monitor",
            "电脑": "computer, computer monitor",
            "偷偷摸鱼": "secretly slacking off at work",
            "上班摸鱼": "slacking off at work",
            "开会摸鱼": "slacking off in a meeting",
            "摸鱼": "slacking off at work",
            # 「办公」短于「办公室*」，仅在办公室短语未命中时作为工作义
            "办公": "working",
            "打工人": "being an office worker",
            "在开会": "in a meeting",
            "开会": "attending a meeting",
            "喝咖啡": "drinking coffee",
            "拿咖啡": "holding a coffee cup",
            "吃泡面": "eating instant noodles",
            "吃外卖": "eating takeout food",
            "刷手机": "scrolling on a phone",
            "看手机": "looking at a phone",
            "写代码": "writing code",
            "写bug": "writing buggy code",
            "修bug": "fixing bugs",
            "掉坑里": "falling into a hole",
            "躺平": "lying flat giving up",
            "疯狂内卷": "grinding competitively",
            "内卷": "grinding competitively",
            "秃头": "losing hair from stress",
            "想哭": "wanting to cry",
            "破防了": "emotionally defeated",
            "破防": "emotionally defeated",
            "干饭": "eating a big meal",
            "恰饭": "having a meal",
            "熬夜": "staying up late",
            "通宵": "staying up all night",
            "玩游戏": "playing a video game",
            "打游戏": "playing a video game",
            "追番": "watching anime",
            "追剧": "binge-watching a show",
            "买买买": "shopping excitedly",
            "逛街": "shopping",
            "搬家": "moving house",
            "下雨": "in the rain",
            "晒太阳": "basking in the sun",
            "发呆": "spacing out",
            "发癫": "going wild playfully",
            "生气中": "being angry",
            "无语中": "being speechless",
            "笑哭": "laughing until crying",
            "捧腹大笑": "laughing hard",
            "在哭": "crying",
            "哭了": "crying",
            "跳舞": "dancing",
            "睡觉": "sleeping",
            "打滚": "rolling on the ground",
            "吃饭": "eating food",
            "上班": "working in an office",
            "下班": "getting off work",
            "跑步": "running",
            "散步": "taking a walk",
            "在草地上": "grass field",
            "草地上": "grass field",
            "草地": "grass field",
            "看书": "reading a book",
            "看书学习": "studying from a book",
            "学习": "studying",
            "考试": "taking an exam",
            "答辩": "giving a presentation defense",
            "面试": "in a job interview",
            "坐地铁": "riding the subway",
            "挤地铁": "crowded on the subway",
            "等公交车": "waiting for a bus",
            "养猫": "caring for a cat",
            "遛狗": "walking a dog",
            "晒猫": "showing off a cat",
            "被砍一刀": "getting hit hard by reality",
            "今天一定要吗": "questioning if it must be done today",
            "这需求": "dealing with a tough requirement",
            "需求变更": "handling a requirement change",
            "提需求": "receiving a new requirement",
            "远程办公": "working remotely",
            "居家办公": "working from home",
            "拍桌子": "slamming the table",
            "摊手": "shrugging helplessly",
            "比心": "making a heart gesture",
            "点赞": "giving a thumbs up",
            "加油": "cheering with encouragement",
            "庆祝": "celebrating",
            "生日快乐": "celebrating a birthday",
            "过生日": "having a birthday",
            "过年": "celebrating the new year",
            "放假": "on vacation",
            "度假": "on holiday",
            "旅游": "traveling",
            "下雨天": "on a rainy day",
            "下雪": "in the snow",
            "热死了": "suffering from extreme heat",
            "冷死了": "freezing cold",
            "困了": "feeling sleepy",
            "好累": "feeling exhausted",
            "好饿": "feeling hungry",
            "好开心": "feeling very happy",
            "好难过": "feeling very sad",
            "好生气": "feeling very angry",
            "无语": "feeling speechless",
            "害怕": "feeling scared",
            "开心": "feeling happy",
            "难过": "feeling sad",
            "生气": "feeling angry",
        }.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    )
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class NormalizedInput:
    """自由输入标准化结果。"""

    raw: str
    english: str
    changed: bool
    explanation: str
    matched_hits: tuple[NormalizedHit, ...] = ()


def contains_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text))


def _match_longest_phrase(remaining: str) -> tuple[str, str] | None:
    """在当前位置做最长短语前缀匹配（词典已按长度降序）。"""
    for zh, en in _PHRASE_MAP:
        if remaining.startswith(zh):
            return zh, en
    return None


def normalize_user_input(text: str | None) -> NormalizedInput:
    """把用户「正在____」文本标准化为适合进 Prompt 的英文片段。

    匹配策略（无分词器）：
    1. 从左到右扫描；
    2. 当前位置最长短语优先；
    3. 未命中的 CJK 单字跳过，因此「在办公室里…」与句首「办公室里…」等价命中；
    4. 「偷偷摸鱼」长于「摸鱼」；「对着电脑办公/工作」与「对着电脑摸鱼」互斥。
    """
    raw = (text or "").strip()
    if not raw:
        return NormalizedInput(raw="", english="", changed=False, explanation="")

    if not contains_cjk(raw):
        cleaned = _SPACE_RE.sub(" ", raw)
        return NormalizedInput(
            raw=raw,
            english=cleaned,
            changed=cleaned != raw,
            explanation=f"自由输入（英文保留）: {cleaned}",
        )

    remaining = raw
    pieces: list[str] = []
    matched_labels: list[str] = []
    raw_hits: list[NormalizedHit] = []

    while remaining:
        hit = _match_longest_phrase(remaining)
        if hit is None:
            # 单字 CJK 无映射：跳过该字并继续，避免把汉字原样塞进英文 prompt
            ch = remaining[0]
            if _CJK_RE.match(ch):
                remaining = remaining[1:]
                continue
            # 拉丁/数字/标点原样收集
            m = re.match(r"^[^\u4e00-\u9fff]+", remaining)
            if m:
                chunk = m.group(0).strip()
                if chunk:
                    pieces.append(chunk)
                remaining = remaining[m.end() :]
            else:
                remaining = remaining[1:]
            continue

        zh, en = hit
        pieces.append(en)
        matched_labels.append(zh)
        en_tags = tuple(t.strip() for t in en.split(",") if t.strip())
        raw_hits.append(NormalizedHit(phrase_zh=zh, en_tags=en_tags))
        remaining = remaining[len(zh) :]

    # 多标签短语拆开后再去重，保持稳定顺序
    english = merge_prompt_tags(*pieces)
    # 冲突排除：已明确 working at a computer 时，去掉误拼的 slacking
    if "working at a computer" in english.casefold():
        english = merge_prompt_tags(
            *[
                tag
                for tag in english.split(",")
                if "slacking" not in tag.strip().casefold()
            ]
        )
    if not english:
        # 无任何可映射片段时，给出安全兜底，避免空 user_prompt 静默丢意图
        english = "posing expressively"
        explanation = (
            f"自由输入含中文但无已知映射，使用兜底描述; 原文: {raw}"
        )
        return NormalizedInput(
            raw=raw, english=english, changed=True, explanation=explanation
        )

    english_set = {
        tag.strip().casefold() for tag in english.split(",") if tag.strip()
    }
    matched_hits = tuple(
        NormalizedHit(
            phrase_zh=h.phrase_zh,
            en_tags=tuple(t for t in h.en_tags if t.casefold() in english_set),
        )
        for h in raw_hits
    )
    labels = "、".join(matched_labels) if matched_labels else "(无短语命中)"
    explanation = f"自由输入标准化: {raw} → {english}（命中: {labels}）"
    return NormalizedInput(
        raw=raw,
        english=english,
        changed=True,
        explanation=explanation,
        matched_hits=matched_hits,
    )
