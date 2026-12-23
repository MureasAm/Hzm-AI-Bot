#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""显式触发 → 系统侧预取（2026-11-05：不再经过 `recall` 工具）。

只认**言语行为**，不认话题：
- 回忆/身份（名字、身份、基本情况）
- 称呼协商
- 天气/冷暖
- 今日日常
- 精确时间/农历

命中后直接取数，把结果作为一条 `【预取】` system 消息注入；
不伪造工具消息，也不依赖模型会不会调工具。
"""
from __future__ import annotations

import re
from datetime import datetime

from . import addressing, context_probe, daily_memory, memory_grounding
from .constants import AT_SELF_MARK

_WEATHER_RE = re.compile(
    r"(天气|几度|多少度|冷不冷|冷吗|热不热|热吗|凉不凉|凉吗|暖和吗|"
    r"下雨|下雪|刮风|风大|风很|降温|升温|气温|寒潮)(?<!角度)"
)
_TODAY_RE = re.compile(r"(我今天|我早上|我中午|我晚上|我今天干嘛|我今天干啥|吃了什么|干啥了|做了什么)")
_CALENDAR_RE = re.compile(r"农历|初几|节气|什么日子")
_YEAR_RE = re.compile(r"前年|去年|今年|明年|后年|(?:现在|当前|今天)(?:是)?(?:哪年|哪一年|几几年|多少年|20\d\d年)")
_YEAR_QUESTION = re.compile(
    r"\s*(?:请问|那|所以)?(?:现在|当前|今天|前年|去年|今年|明年|后年)"
    r"(?:到底|应该)?(?:是|是不是|不是)?(?:哪年|哪一年|几几年|多少年|20\d\d年?)"
    r"[吗么吧呢啊呀了？?！!，,。\s]*(?:有什么问题|对吗|对吧|没错吧)?[？?。\s]*"
)
_CLOCK_PLACE = r"(?:你(?:那边|那里|那儿|那)|我(?:这边|这里|这儿|这)|国内|北京|墨尔本|澳洲)(?:当地)?(?:时间)?"
_CLOCK_QUESTION_RE = re.compile(
    r"(?:^|[，,。！？!?；;：:\n])\s*(?:(?:请问|问一下|告诉我|帮我看看)\s*)?"
    rf"(?:{_CLOCK_PLACE}\s*)?(?:(?:现在|此刻|这会儿|目前|都)\s*)?"
    rf"(?:{_CLOCK_PLACE}\s*)?(?:是\s*)?几点(?:钟|几分(?:钟)?)?[了呀啊呢吗嘛哦]*"
    r"\s*(?=$|[，,。！？!?；;\n])"
)

# 从“X天气/气温/几度”里抠出地点；probe 的扩写句通常会把“坡县”规范成“新加坡”。
_PLACE_RE = re.compile(
    r"([一-龥]{2,8})(?:那边|那里|的)?(?:天气|气温|几度|多少度|冷不冷|热不热)"
)
_PLACE_NOISE = ("现在", "今天", "明天", "昨天", "那边", "那里", "这里", "用户", "问", "查", "在", "户")
# 常见昵称 → 和风能解析的城市名（只收天气问句里会出现的）
_PLACE_ALIASES = {"坡县": "新加坡", "坡坡": "新加坡", "袋鼠国": "澳大利亚"}


def place_from_text(text: str) -> str:
    """从天气问句/扩写句里抠地名；扣不出来返回空串。"""
    m = _PLACE_RE.search(text or "")
    if not m:
        return ""
    place = m.group(1)
    for w in _PLACE_NOISE:
        place = place.replace(w, "")
    return _PLACE_ALIASES.get(place, place) if 1 < len(place) <= 8 else ""


def _weather_subject(msg: str) -> str:
    if any(k in msg for k in ("你那边", "你那里", "你那", "澳洲", "墨尔本")):
        return "her"
    if any(k in msg for k in ("我这边", "我这里", "我这", "我们这")):
        return "user"
    return ""


def asks_calendar_year(msg: str) -> bool:
    """仅日历换算由本地回答。带公开事件的年份问题仍可查资料。"""
    return bool(_YEAR_QUESTION.fullmatch((msg or "").replace(AT_SELF_MARK, "")))


def asks_current_time(msg: str) -> bool:
    """识别问此刻钟点的句子，包括「几点？」和带地点的问法。"""
    return bool(_CLOCK_QUESTION_RE.search((msg or "").replace(AT_SELF_MARK, "")))


def requests_for(msg: str) -> list[dict]:
    """返回本轮需要预取的请求；空 = 不是显式场景。"""
    m = msg or ""
    out: list[dict] = []
    if _WEATHER_RE.search(m):
        out.append({"kind": "weather", "subject": _weather_subject(m),
                    "when": "now", "query": "现在天气"})
    if _TODAY_RE.search(m):
        out.append({"kind": "daily", "subject": "user", "when": "today",
                    "query": "用户今天的日常事件"})
    if asks_current_time(m) or _CALENDAR_RE.search(m):
        out.append({"kind": "perception", "when": "now", "query": "现在几点、农历日期"})
    if _YEAR_RE.search(m) or asks_calendar_year(m):
        out.append({"kind": "year", "when": "now", "query": "北京时间对应的公历年份"})
    return out


async def prefetch(*, user_id: str, msg: str, store, user_city: str,
                   deepseek_client=None, zhipu_client=None, is_group: bool = False,
                   now=None) -> tuple[str, list]:
    """命中显式场景就取数；返回 (渲染好的 system 文本, 条目摘要)。失败/空返回空串。"""
    reqs = requests_for(msg)
    if not reqs:
        return "", []
    lines: list[str] = []
    for r in reqs:
        kind = r.get("kind")
        try:
            if kind == "weather":
                if not is_group:
                    continue          # 私聊的天气已在【当前状态】动态段里，别重复注

                subject = r.get("subject") or ""
                city = user_city if subject != "her" else ""
                if subject == "user" and not city:
                    continue
                await context_probe.warm_weather(city)
                text = context_probe.weather_now(city)
                if text:
                    lines.append(text)
            elif kind == "daily":
                entries = daily_memory.recall_items(user_id)
                denied = memory_grounding.unique_denials(
                    entries, "text", addressing.denied_topics(msg) | addressing.denied_current_topics(msg))
                entries = [e for e in entries if e not in denied]
                body = "；".join(
                    daily_memory.render_entry(e, now=now or datetime.now())
                    for e in entries[:4]
                )
                if body:
                    lines.append(f"今天：{body}")
            elif kind == "year":
                lines.insert(0, "按北京时间，" + context_probe.calendar_years(now))
            elif kind == "perception":
                text = context_probe.perception_now(now=now)
                if text:
                    lines.append(text)
        except Exception:
            continue
    lines = list(dict.fromkeys(x for x in lines if x))
    if not lines:
        return "", []
    head = "【预取】"
    clock_note = "当前时间按对方问的时区报到分钟。" if asks_current_time(msg) else ""
    tail = f"\n（这些是用户这一轮明确问到的，直接用；没有的不要编。{clock_note}）"
    body = "；".join(lines)[:min(360, 400 - len(head) - len(tail))]
    return f"{head}{body}{tail}", lines


__all__ = ["requests_for", "prefetch", "place_from_text", "asks_current_time", "asks_calendar_year"]
