"""B站分享视频的轻量资料包：公开接口取元数据 / 标签 / 弹幕 / 热评，按 bvid 缓存。

不下载视频、不做语音转写。弹幕和热评只是网友的围观视角，不是视频原话，
注入文本时明确标注这一点，避免角色把网友观点当成视频内容复述。
可选地用 AUX 辅助链压成 1~2 句"大概内容"；摘要失败时只用原始资料，不影响回复。
"""
import asyncio
import html
import json
import re
import time
from collections import Counter

import httpx

from .bili_bridge import _BILI_UA
from .bg import spawn
from .config import (
    _get_clients, _get_model_name, aux_clients_or, aux_model,
    extract_chat_content, get_flag, log_cache_usage,
)
from .constants import PROJECT_ROOT, THINKING_DISABLED

CACHE_FILE = PROJECT_ROOT / "data" / "video_cache.json"
_CACHE_TTL = 7 * 86400
_CACHE_MAX = 200
_FETCH_TIMEOUT = 6.0
_WAIT_TIMEOUT = 5.0
_AUX_TIMEOUT = 8.0
_CONTEXT_MAX = 1500
_SUMMARY_MAX = 120
_DANMAKU_CHARS_MAX = 2_000_000

_BV_RE = re.compile(r"BV[0-9A-Za-z]{10}")
_LINK_RE = re.compile(
    r"https?://(?:b23\.tv|(?:www\.|m\.)?bilibili\.com/video)/[^\s\]）)】\"'<>]+",
    re.I,
)

_HEADERS = {"User-Agent": _BILI_UA, "Referer": "https://www.bilibili.com/"}
_DETAIL_API = "https://api.bilibili.com/x/web-interface/view/detail"
_VIEW_API = "https://api.bilibili.com/x/web-interface/view"
_TAG_API = "https://api.bilibili.com/x/tag/archive/tags"
_REPLY_API = "https://api.bilibili.com/x/v2/reply/main"

_SUMMARY_PROMPT = (
    "下面是一个B站视频的公开标题、标签、弹幕和热评（都不是视频原话，只是围观者的说法）。"
    "用1~2句中文（不超过120字）说明这个视频大概在聊什么、讨论焦点或氛围是什么。"
    "只根据给出的资料，不要编造视频画面、剧情或结论；资料不足就写明「从弹幕和热评看……」"
    "并保留不确定。直接输出概括正文。"
)

_cache: dict | None = None
_inflight: dict[str, asyncio.Task] = {}


def enabled() -> bool:
    return get_flag("VIDEO_INFO", "1").strip().lower() not in ("0", "false", "no", "off")


def _summary_enabled() -> bool:
    return get_flag("VIDEO_SUMMARY", "1").strip().lower() not in ("0", "false", "no", "off")


def find_video_url(text: str) -> str:
    """从消息文本里找第一条 B站视频链接（b23.tv 短链或 bilibili.com/video/...）。"""
    if not text:
        return ""
    match = _LINK_RE.search(text)
    return match.group(0).rstrip(".,;，。；") if match else ""


def _bv_in(text: str) -> str:
    match = _BV_RE.search(text or "")
    return match.group(0) if match else ""


def _clean(text: str, limit: int = 80) -> str:
    value = " ".join(str(text or "").split())
    return value[:limit] + "…" if len(value) > limit else value


def _fmt_count(value) -> str:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return "0"
    if number >= 100_000_000:
        return f"{number / 100_000_000:.1f}亿".replace(".0亿", "亿")
    if number >= 10_000:
        return f"{number / 10_000:.1f}万".replace(".0万", "万")
    return str(number)


def _fmt_duration(seconds) -> str:
    try:
        total = max(0, int(seconds))
    except (TypeError, ValueError):
        return ""
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def _load_cache() -> dict:
    global _cache
    if _cache is not None:
        return _cache
    try:
        data = json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        _cache = data if isinstance(data, dict) else {}
    except Exception:
        _cache = {}
    return _cache


def _cached(bvid: str) -> str:
    entry = _load_cache().get(bvid)
    if isinstance(entry, dict) and time.time() - float(entry.get("t") or 0) < _CACHE_TTL:
        return str(entry.get("context") or "")
    return ""


def _cached_for(url: str) -> str:
    """短链 url 本身不带 BV 号，按缓存里记的来源链接再认一次。"""
    bvid = _bv_in(url)
    if bvid:
        return _cached(bvid)
    now = time.time()
    for entry in _load_cache().values():
        if (isinstance(entry, dict) and entry.get("url") == url
                and now - float(entry.get("t") or 0) < _CACHE_TTL):
            return str(entry.get("context") or "")
    return ""


def _store(bvid: str, context: str, title: str = "", url: str = "") -> None:
    cache = _load_cache()
    cache[bvid] = {"t": time.time(), "context": context, "title": _clean(title, 60), "url": url}
    if len(cache) > _CACHE_MAX:
        keep = sorted(cache.items(), key=lambda kv: float((kv[1] or {}).get("t") or 0),
                      reverse=True)[:_CACHE_MAX]
        cache.clear()
        cache.update(dict(keep))
    try:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as error:
        print(f"[视频资料] 缓存写入失败（忽略）: {error}")


def _parse_danmaku(xml_text: str) -> list[str]:
    if not xml_text:
        return []
    return [html.unescape(m).strip() for m in
            re.findall(r"<d\b[^>]*>([^<]+)</d>", xml_text[:_DANMAKU_CHARS_MAX])]


def _danmaku_highlights(texts: list[str]) -> tuple[list[str], list[str]]:
    """高频重复 + 全时段均匀采样，分别看"大家反复刷什么"和"随口都在说什么"。"""
    cleaned = [t for t in texts if 0 < len(t) <= 40]
    counts = Counter(cleaned)
    repeated = [f"{t}({n}次)" for t, n in counts.most_common(20) if n >= 3][:6]
    repeated_set = {t for t in cleaned if counts[t] >= 3}
    picks = []
    if cleaned:
        step = max(1, len(cleaned) // 10)
        for text in cleaned[::step]:
            if len(text) < 2 or text in repeated_set or text in picks:
                continue
            picks.append(text[:30])
            if len(picks) >= 8:
                break
    return repeated, picks


def _pick_comments(replies) -> list[str]:
    out = []
    for reply in sorted((r for r in (replies or []) if isinstance(r, dict)),
                        key=lambda r: r.get("like") or 0, reverse=True):
        message = _clean((reply.get("content") or {}).get("message") or "", 50)
        if not message:
            continue
        out.append(f"[{_fmt_count(reply.get('like'))}赞] {message}")
        if len(out) >= 5:
            break
    return out


async def _get_json(client, url: str, params: dict) -> dict:
    resp = await client.get(url, params=params)
    # B站 WAF 被拦时返回 412 HTML——先看状态和类型，别让 .json() 抛得莫名其妙
    if resp.status_code != 200 or "json" not in (resp.headers.get("content-type") or ""):
        raise RuntimeError(f"HTTP {resp.status_code}")
    data = resp.json()
    return data if isinstance(data, dict) else {}


async def _fetch_view(client, bvid: str) -> tuple[dict, list[str]]:
    """detail 接口一次带回 View + Tags；被 WAF 拦时退回旧 view 接口。"""
    try:
        payload = await _get_json(client, _DETAIL_API, {"bvid": bvid})
        data = payload.get("data") if payload.get("code") == 0 else None
        view = data.get("View") if isinstance(data, dict) else None
        if isinstance(view, dict) and view.get("bvid"):
            tags = [_clean(t.get("tag_name") or "", 12)
                    for t in (data.get("Tags") or []) if isinstance(t, dict)]
            return view, [t for t in tags if t]
    except Exception:
        pass
    try:
        payload = await _get_json(client, _VIEW_API, {"bvid": bvid})
        data = payload.get("data") if payload.get("code") == 0 else None
        if isinstance(data, dict) and data.get("bvid"):
            return data, []
    except Exception:
        pass
    return {}, []


async def _fetch_tags(client, bvid: str) -> list[str]:
    try:
        data = await _get_json(client, _TAG_API, {"bvid": bvid})
        return [_clean(t.get("tag_name") or "", 12)
                for t in (data.get("data") or []) if isinstance(t, dict)]
    except Exception:
        return []


async def _fetch_comments(client, aid) -> list[str]:
    try:
        data = await _get_json(client, _REPLY_API, {"type": 1, "oid": aid, "mode": 3})
        replies = (data.get("data") or {}).get("replies") or []
        return _pick_comments(replies)
    except Exception:
        return []


async def _fetch_danmaku(client, cid) -> list[str]:
    try:
        resp = await client.get(f"https://comment.bilibili.com/{cid}.xml")
        if resp.status_code != 200:
            return []
        return _parse_danmaku(resp.text)
    except Exception:
        return []


async def _fetch_raw(url: str) -> dict:
    async with httpx.AsyncClient(timeout=httpx.Timeout(_FETCH_TIMEOUT), headers=_HEADERS,
                                 follow_redirects=True) as client:
        bvid = _bv_in(url)
        if not bvid:
            resp = await client.get(url)
            bvid = _bv_in(str(resp.url)) or _bv_in(resp.text[:100_000])
        if not bvid:
            print("[视频资料] 链接里没解析出 BV 号")
            return {}
        view, tags = await _fetch_view(client, bvid)
        if not view:
            print("[视频资料] view 接口失败（可能被风控拦截）")
            return {}
        aid, cid = view.get("aid"), view.get("cid")
        tags_job = asyncio.sleep(0, result=tags) if tags else _fetch_tags(client, bvid)
        tags, comments, danmaku = await asyncio.gather(
            tags_job,
            _fetch_comments(client, aid) if aid else asyncio.sleep(0, result=[]),
            _fetch_danmaku(client, cid) if cid else asyncio.sleep(0, result=[]),
        )
        stat = view.get("stat") if isinstance(view.get("stat"), dict) else {}
        owner = view.get("owner") if isinstance(view.get("owner"), dict) else {}
        return {
            "bvid": str(view.get("bvid") or bvid),
            "title": _clean(view.get("title") or "", 80),
            "owner": _clean(owner.get("name") or "", 40),
            "duration": _fmt_duration(view.get("duration")),
            "tname": _clean(view.get("tname") or "", 20),
            "desc": _clean(view.get("desc") or "", 120),
            "tags": [_clean(t, 12) for t in tags if t][:8],
            "stat": stat,
            "danmaku_texts": danmaku,
            "danmaku_count": len(danmaku),
            "comments": comments,
        }


def _raw_block(info: dict) -> str:
    lines = []
    title = info.get("title") or "（无标题）"
    meta = [f"UP主：{info.get('owner') or '未知'}"]
    if info.get("duration"):
        meta.append(f"时长：{info['duration']}")
    if info.get("tname"):
        meta.append(f"分区：{info['tname']}")
    lines.append(f"标题：{title}")
    lines.append(" ｜ ".join(meta))
    stat = info.get("stat") or {}
    stats = [f"播放 {_fmt_count(stat.get('view'))}", f"点赞 {_fmt_count(stat.get('like'))}",
             f"投币 {_fmt_count(stat.get('coin'))}", f"收藏 {_fmt_count(stat.get('favorite'))}",
             f"评论 {_fmt_count(stat.get('reply'))}"]
    lines.append("数据：" + " · ".join(stats))
    if info.get("tags"):
        lines.append("标签：" + "、".join(info["tags"]))
    desc = info.get("desc") or ""
    if desc and desc not in ("-", "无"):
        lines.append("简介：" + desc)
    repeated, picks = _danmaku_highlights(info.get("danmaku_texts") or [])
    if repeated:
        lines.append("弹幕高频：" + "、".join(repeated))
    if picks:
        lines.append("弹幕摘录：" + "；".join(picks))
    if info.get("comments"):
        lines.append("热评：" + "；".join(info["comments"]))
    return "\n".join(lines)


def _compose(raw: str, summary: str) -> str:
    header = ("【B站视频资料（自动获取，不是对方原话；弹幕和评论只是网友说法，"
              "不代表视频画面内容，别把网友观点说成视频里讲的）】")
    body = f"大概内容（据元数据/弹幕/评论整理）：{summary}\n{raw}" if summary else raw
    return f"{header}\n{body}"[:_CONTEXT_MAX]


async def _summarize(raw: str) -> str:
    try:
        client, _ = aux_clients_or(_get_clients)
        resp = await asyncio.wait_for(client.chat.completions.create(
            model=aux_model(_get_model_name()),
            messages=[{"role": "system", "content": _SUMMARY_PROMPT},
                      {"role": "user", "content": raw[:2200]}],
            temperature=0,
            max_tokens=200,
            **THINKING_DISABLED,
        ), timeout=_AUX_TIMEOUT)
        log_cache_usage(resp, "视频资料摘要")
        return _clean(extract_chat_content(resp) or "", _SUMMARY_MAX)
    except Exception as error:
        print(f"[视频资料] AUX 摘要失败（只保留原始资料）: {type(error).__name__}")
        return ""


async def _build_context(url: str) -> str:
    started = time.monotonic()
    try:
        info = await _fetch_raw(url)
        if not info:
            return ""
        raw = _raw_block(info)
        summary = await _summarize(raw) if _summary_enabled() else ""
        context = _compose(raw, summary)
        _store(info["bvid"], context, info.get("title") or "", url=url)
        print(f"[视频资料] {info['bvid']}「{_clean(info.get('title') or '', 24)}」"
              f"弹幕 {info.get('danmaku_count', 0)} 条 / 热评 {len(info.get('comments') or [])} 条"
              f"{' / 已摘要' if summary else ''}（{time.monotonic() - started:.1f}s）")
        return context
    except Exception as error:
        print(f"[视频资料] 获取失败（忽略，不影响回复）: {type(error).__name__}: {error}")
        return ""


async def _context_for_url(url: str) -> str:
    if context := _cached_for(url):
        return context
    task = _inflight.get(url)
    if task is None:
        task = spawn(_build_context(url))
        _inflight[url] = task
        task.add_done_callback(lambda _t, key=url: _inflight.pop(key, None))
    try:
        return await asyncio.wait_for(asyncio.shield(task), timeout=_WAIT_TIMEOUT)
    except Exception:
        return ""


async def prefetch(text: str) -> None:
    """收到消息时后台提前拉取，结果进缓存；回复前 `enrich_text` 直接命中。"""
    if not enabled():
        return
    url = find_video_url(text or "")
    if not url:
        return
    try:
        await _context_for_url(url)
    except Exception:
        pass


async def enrich_text(text: str) -> str:
    """识别消息里的第一条 B站视频链接并返回资料包文本；没有链接/失败返回空串。"""
    if not enabled():
        return ""
    url = find_video_url(text or "")
    if not url:
        return ""
    return await _context_for_url(url)
