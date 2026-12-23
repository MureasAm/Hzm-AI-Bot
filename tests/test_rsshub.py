"""RSSHub 与平台原接口共用水位线，测试不访问外网或真实状态。"""
import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest

from src.plugins.chatbot import _rsshub as rss, bili_bridge as bb, weibo_bridge as wb


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    for module in (bb, wb):
        monkeypatch.setattr(module, "_load_state", dict)
        monkeypatch.setattr(module, "_save_state", lambda state: None)
        monkeypatch.setattr(module, "compose_proactive", AsyncMock(return_value="主动发言"))
    monkeypatch.setattr(bb, "_ITEMS_CACHE", {})
    monkeypatch.setattr(bb, "_get_emote_map", AsyncMock(return_value={}))


def bili(key, content):
    return {"url": f"https://t.bilibili.com/{key}", "content_html": content}


def test_bili_feed():
    photo = "https://i0.hdslb.com/bfs/new_dyn/p.jpg"
    post = rss.parse_latest([
        bili(9, "置顶"), bili(10, f'今天&amp;明天<br>周表<img src="{photo}"><img src="{photo}"><br>图文地址：https://www.bilibili.com/opus/10')
    ], "1", True)
    assert post["id"] == "10"
    assert post["text"] == "今天&明天\n周表"
    assert post["image_urls"] == [photo]
    assert not post["is_repost"] and not post["is_live_notice"]
    assert rss.parse_latest([bili(11, "看看<br>//转发自: @某人")], "1", True)["is_repost"]
    card = '标题<br>直播间地址：<a href="https://live.bilibili.com/2">https://live.bilibili.com/2</a>'
    assert rss.parse_latest([bili(12, card)], "1", True)["is_live_notice"]


def test_weibo_feed():
    post = rss.parse_latest([{
        "id": "https://weibo.com/1/Rw4Elcwhp",
        "content_html": '图<img alt="[笑]" src="//face.example/x"><img src="//tvax4.sinaimg.cn/large/p.jpg">'
                        '<img src="http://127.0.0.1/x"><blockquote>转发</blockquote>',
    }], "1", False)
    assert post["id"] == "5376443732984023"
    assert post["text"].startswith("图[笑]")
    assert post["image_urls"] == ["https://tvax4.sinaimg.cn/large/p.jpg"]
    assert post["is_repost"]


@pytest.mark.parametrize("items", [[], [{"url": "https://weibo.com/2/Rw4Elcwhp"}], [bili(1, "")]])
def test_bad_feed(items):
    with pytest.raises(ValueError):
        rss.parse_latest(items, "1", True)


async def test_public_feed_and_api_share_watermark(monkeypatch):
    m = wb.WeiboMonitor()
    m.uid = "1"
    m._push = AsyncMock()
    m._fetch_post_once = AsyncMock(return_value={"id": "5376443732984023"})
    monkeypatch.setattr(wb, "get_weibo_cookie", lambda: "")
    monkeypatch.setenv("RSSHUB_BASE_URL", "http://localhost:1200/")
    replies = iter(["RvVcCmM13", "Rw4Elcwhp", None, None, "Rw4Elcwhp"])

    async def get(client, url, params):
        assert url == "http://localhost:1200/weibo/user/1"
        assert params == {"format": "json"} and not client.cookies
        bid = next(replies)
        if bid is None:
            raise httpx.ReadTimeout("offline")
        return httpx.Response(200, request=httpx.Request("GET", url), json={
            "items": [{"url": f"https://weibo.com/1/{bid}", "content_html": "你好"}]})

    monkeypatch.setattr(httpx.AsyncClient, "get", get)
    await m.poll_once(None)
    m._push.assert_not_called()
    await m.poll_once(None)
    await m.poll_once(None)
    m._fetch_post_once.assert_not_called()
    monkeypatch.setattr(wb, "get_weibo_cookie", lambda: "SUB=test")
    await m.poll_once(None)
    await m.poll_once(None)
    m._fetch_post_once.assert_awaited_once()
    assert m.state["last_post_id"] == "5376443732984023"
    m._push.assert_awaited_once_with(None, "主动发言", image_paths=[], voice=True)


async def test_refresh_pin_even_if_feed_unchanged(monkeypatch):
    m = bb.BiliMonitor()
    m.uid = "1"
    m.state["last_dynamic_id"] = "10"
    m._push = AsyncMock()
    monkeypatch.setattr(rss, "fetch", AsyncMock(return_value=rss.parse_latest([bili(10, "正文[笑]")], "1", True)))

    async def refresh(uid, attempts):
        bb._cache_dynamic_items(uid, [{"id_str": "8", "modules": {
            "module_tag": {"text": "置顶"}, "module_dynamic": {"major": {
                "type": "MAJOR_TYPE_OPUS", "opus": {"pics": [{"url": "https://i0.hdslb.com/week.jpg"}]}}}}}])

    fetch = AsyncMock(side_effect=refresh)
    monkeypatch.setattr(bb, "_fetch_dynamic_items", fetch)
    await m.poll_once(None, "dynamic")
    await m.poll_once(None, "dynamic")
    assert m.state["pinned_id"] == "8"
    assert m.state["pinned_pic_hashes"] == ["week"]
    fetch.assert_awaited_once()
    bb._get_emote_map.assert_not_awaited()
    m._push.assert_not_called()


async def test_bili_fallback_and_recovery(monkeypatch):
    m = bb.BiliMonitor()
    m.uid = "1"
    m.state["last_dynamic_id"] = "9"
    m._push = AsyncMock()
    post = rss.parse_latest([bili(10, "本周周表已更新")], "1", True)
    monkeypatch.setattr(rss, "fetch", AsyncMock(side_effect=[post, TimeoutError(), post.copy()]))
    monkeypatch.setattr(bb, "fetch_latest_dynamic", AsyncMock(return_value={"id": "10", "text": "正文"}))
    monkeypatch.setattr(bb, "_fetch_dynamic_items", AsyncMock(side_effect=TimeoutError()))
    m._next_pin_check = float("inf")
    for _ in range(3):
        await m._check_dynamic(None)
    bb._fetch_dynamic_items.assert_awaited_once()
    assert m.state["last_dynamic_id"] == "10"
    m._push.assert_awaited_once()


async def test_slow_feed_does_not_block_live(monkeypatch):
    m = bb.BiliMonitor()
    m.uid = "1"
    m._push = AsyncMock()
    m._fetch_live_status = AsyncMock(side_effect=[
        {"live_status": 0}, {"live_status": 1, "title": "直播"}, {"live_status": 0}])
    wait = asyncio.Event()

    async def slow():
        await wait.wait()
        raise TimeoutError

    m._fetch_latest_dynamic = slow
    task = asyncio.create_task(m.poll_once(None, "dynamic"))
    await asyncio.sleep(0)
    await m.poll_once(None, "live")
    m._fetch_live_status.assert_awaited_once()
    m._push.assert_not_called()
    await m.poll_once(None, "live")
    await m.poll_once(None, "live")
    assert m._push.await_count == 2 and not task.done()
    wait.set()
    await task
    assert m._live_primed and not m._dynamic_primed


async def test_emote_lookup_only_for_new_text_posts(monkeypatch):
    m = bb.BiliMonitor()
    m.uid = "1"
    m._next_pin_check = float("inf")
    m._push = AsyncMock()
    post = rss.parse_latest([bili(12, "正文[笑]")], "1", True)
    monkeypatch.setattr(rss, "fetch", AsyncMock(side_effect=[post.copy(), post.copy()]))
    await m._check_dynamic(None)
    await m._check_dynamic(None)
    bb._get_emote_map.assert_awaited_once()
    bb.compose_proactive.assert_awaited_once_with("正文", "B站", image_paths=None)
    m._push.assert_awaited_once()


async def test_source_logs_follow_successful_reads(monkeypatch, capsys):
    m = bb.BiliMonitor()
    m.uid = "1"
    req = httpx.Request("GET", "http://localhost/private-key")
    resp = httpx.Response(503, request=req, text="CaptchaError: hidden detail")
    error = httpx.HTTPStatusError("secret", request=req, response=resp)
    post = {"id": "10", "text": "正文"}
    fetch = AsyncMock(side_effect=[post, post, error, error, post, post])
    monkeypatch.setattr(rss, "fetch", fetch)
    fallback = AsyncMock(return_value=post.copy())
    monkeypatch.setattr(bb, "fetch_latest_dynamic", fallback)
    for _ in range(6):
        await m._fetch_latest_dynamic()
    log = capsys.readouterr().out
    assert log.count("[B站] RSSHub 接入成功") == 1
    assert log.count("HTTP 503，源站风控") == 1
    assert log.count("原接口获取成功") == 1
    assert log.count("[B站] RSSHub 已恢复") == 1
    assert "private-key" not in log and "hidden detail" not in log
    assert fallback.await_count == 2


async def test_first_success_after_outage(monkeypatch, capsys):
    m = wb.WeiboMonitor()
    m.uid = "1"
    monkeypatch.setattr(wb, "get_weibo_cookie", lambda: "")
    monkeypatch.setattr(rss, "fetch", AsyncMock(side_effect=[ValueError(), {"id": "123"}]))
    with pytest.raises(RuntimeError):
        await m._fetch_latest_post()
    assert "成功" not in capsys.readouterr().out
    await m._fetch_latest_post()
    assert "[微博] RSSHub 接入成功，最新动态 ID=123" in capsys.readouterr().out


async def test_pin_timeout_does_not_delay_next_rsshub_post(monkeypatch):
    from types import SimpleNamespace
    m = bb.BiliMonitor()
    m.uid = "1"
    m._push = AsyncMock()
    m._check_week_table = AsyncMock()
    now = [0]
    monkeypatch.setattr(bb, "time", SimpleNamespace(monotonic=lambda: now[0]))
    monkeypatch.setattr(bb, "_cached_dynamic_items", lambda uid: None)
    refresh = AsyncMock(side_effect=[TimeoutError(), None])
    monkeypatch.setattr(bb, "_fetch_dynamic_items", refresh)

    async def poll(key, text):
        post = rss.parse_latest([bili(key, text)], "1", True)
        await m._check_dynamic(None, dict(post, rsshub=True))

    await poll(10, "第一条普通动态")
    assert m._push.await_count == 1
    now[0] = 120
    await poll(11, "第二条普通动态")
    refresh.assert_awaited_once_with("1", attempts=3)
    assert m._push.await_count == 2
    now[0] = 240
    await poll(12, "本周周表已更新")
    assert refresh.await_count == 2
    assert m._check_week_table.await_args.kwargs["announcement"]["id"] == "12"
    await poll(12, "本周周表已更新")
    assert refresh.await_count == 2
    assert m._push.await_count == 3
