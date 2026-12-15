"""只处理 RSSHub JSON Feed 到现有监听字段的转换，不另存推送状态。"""
import re
from html.parser import HTMLParser
from urllib.parse import urlsplit

import httpx

from .config import get_flag

_B62 = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _weibo_mid(bid: str) -> str:
    # 微博短链从右向左每 4 位 base62 对应 7 位十进制，不能整串转进制。
    if bid.isdigit() and len(bid) >= 15:
        return bid
    mid = 0
    for end in reversed(range(len(bid), 0, -4)):
        chunk = 0
        for char in bid[max(0, end - 4):end]:
            chunk = chunk * 62 + _B62.index(char)
        if chunk >= 10_000_000:
            raise ValueError("微博短链分段无效")
        mid = mid * 10_000_000 + chunk
    return str(mid)


class _Body(HTMLParser):
    def __init__(self, domain):
        super().__init__()
        self.domain = domain
        self.parts = []
        self.photos = []
        self.quote = False

    def handle_data(self, data):
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in ("br", "p", "div"):
            self.parts.append("\n")
        elif tag == "blockquote":
            self.quote = True
        elif tag == "img":
            a = dict(attrs)
            src = a.get("src") or ""
            src = "https:" + src if src.startswith("//") else src
            alt = a.get("alt") or ""
            if alt.startswith("["):
                self.parts.append(alt)
                return
            url = urlsplit(src)
            if (url.scheme in ("http", "https") and (url.hostname or "").endswith(self.domain)
                    and not re.search(r"/(face|emote|emoticon|avatar|icon|timeline_card_small)/", url.path)
                    and src not in self.photos):
                self.photos.append(src)


def parse_latest(items: list, uid: str, bili: bool) -> dict:
    pattern = (r"https?://(?:t\.bilibili\.com/|www\.bilibili\.com/opus/)([0-9]{1,22})"
               if bili else rf"https?://(?:weibo\.com/{re.escape(uid)}/|m\.weibo\.cn/(?:status|detail)/)([a-zA-Z0-9]{{1,20}})")
    latest = None
    for item in items:
        for field in ("id", "url"):
            match = re.fullmatch(pattern + r"/?(?:[?#].*)?", item.get(field) or "")
            if match:
                break
        if not match:
            raise ValueError("无法识别 RSSHub 条目链接")
        key = match[1] if bili else _weibo_mid(match[1])
        if not int(key):
            raise ValueError("动态 ID 无效")
        if latest is None or int(key) > int(latest[0]):
            latest = key, item, match[0]
    if not latest:
        raise ValueError("RSSHub 订阅为空")
    key, item, link = latest
    body = _Body(".hdslb.com" if bili else ".sinaimg.cn")
    body.feed(item.get("content_html") or "")
    body.close()
    text = "".join(body.parts).strip() or item.get("content_text") or ""
    if bili:
        # RSSHub 给图文和视频附加跳转行，不能把它交给主动发言当成作者原文。
        text = re.sub(r"(?:^|\n)(?:图文|专栏|视频|合集|剧集|课程|音频)?地址：https?://"
                      r"(?:[\w-]+\.)?bilibili\.com/\S+$", "", text).strip()
    if not text and not body.photos:
        text = item.get("title") or ""
        if not text:
            raise ValueError("RSSHub 条目无内容")
    return {
        "id": key, "text": text, "image_urls": body.photos, "url": link,
        "is_repost": ("//转发自:" in text) if bili else body.quote,
        "is_live_notice": bili and bool(re.search(r"直播间地址：\s*https?://live\.bilibili\.com/\d+", text)),
    }


async def fetch(uid: str, *, bili: bool) -> dict:
    base = get_flag("RSSHUB_BASE_URL", "http://127.0.0.1:1200").rstrip("/")
    route = "bilibili/user/dynamic" if bili else "weibo/user"
    async with httpx.AsyncClient(timeout=15, trust_env=False) as client:
        response = await client.get(f"{base}/{route}/{uid}", params={"format": "json"})
        response.raise_for_status()
        return parse_latest(response.json()["items"], str(uid), bili)
