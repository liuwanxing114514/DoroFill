"""中文自由输入 → 英文描述片段（规则词典，无外部翻译 API）。

预设情绪/动作仍由角色包 ``presets`` 映射；本模块只处理「正在____」自由文本。
纯英文（含常见标点）原样保留；含 CJK 时按最长匹配替换已知短语。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# 常见斗图/表情意图短语（长词优先匹配）
_PHRASE_MAP: tuple[tuple[str, str], ...] = tuple(
    sorted(
        {
            "加班赶方案": "working overtime to finish a proposal",
            "加班": "working overtime",
            "赶方案": "rushing to finish a proposal",
            "赶工": "rushing a project",
            "摸鱼": "slacking off at work",
            "打工人": "being an office worker",
            "上班摸鱼": "slacking off at the office",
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
            "开会摸鱼": "slacking off in a meeting",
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


def contains_cjk(text: str) -> bool:
    return bool(_CJK_RE.search(text))


def normalize_user_input(text: str | None) -> NormalizedInput:
    """把用户「正在____」文本标准化为适合进 Prompt 的英文片段。"""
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

    while remaining:
        hit: tuple[str, str] | None = None
        for zh, en in _PHRASE_MAP:
            if remaining.startswith(zh):
                hit = (zh, en)
                break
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
        remaining = remaining[len(zh) :]

    english = ", ".join(dict.fromkeys(p for p in pieces if p))
    if not english:
        # 无任何可映射片段时，给出安全兜底，避免空 user_prompt 静默丢意图
        english = "posing expressively"
        explanation = (
            f"自由输入含中文但无已知映射，使用兜底描述; 原文: {raw}"
        )
        return NormalizedInput(
            raw=raw, english=english, changed=True, explanation=explanation
        )

    labels = "、".join(matched_labels) if matched_labels else "(无短语命中)"
    explanation = f"自由输入标准化: {raw} → {english}（命中: {labels}）"
    return NormalizedInput(
        raw=raw, english=english, changed=True, explanation=explanation
    )
