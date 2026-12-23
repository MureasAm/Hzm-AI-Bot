# -*- coding: utf-8 -*-
"""置顶动态里的周表图：换图/公告触发 **静默同步 schedule.json**，不再主动推送。

2026-11-09 实测：置顶项 `module_tag.text == "置顶"`，周表是图集第 4 张
（882×1080，`SCHEDULE 11月9日-11月15日`）。换图 = CDN 文件名哈希变，
pub_ts 不变（编辑更新），所以不能靠动态 id/时间判。

2026-12-08 用户改定：抓取只负责把周表写进注入数据；她自己的「周表已更新」
动态由普通动态链路照常推送，这条通道**不许发消息**。
"""
from pathlib import Path

import pytest

from src.plugins.chatbot import bili_bridge as bb


class FakeBot:
    async def get_friend_list(self):
        return []

    async def send_private_msg(self, user_id=None, message=None):
        pass


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    async def _none(*a, **k):
        return None
    monkeypatch.setattr(bb, "compose_proactive", _none)
    monkeypatch.setattr(bb, "_ITEMS_CACHE", {})
    monkeypatch.setattr(bb, "_save_state", lambda s: None)


def _make(state):
    m = bb.BiliMonitor()
    m.uid = "1"
    m.state = dict(state)
    return m


def _pinned(hashes, pid="p1"):
    return {"id": pid, "text": "置顶",
            "image_urls": [f"https://i0.hdslb.com/bfs/new_dyn/{h}.png" for h in hashes],
            "pic_hashes": list(hashes)}


def _setup(monkeypatch, pinned, state, download_ok=True):
    """打桩：置顶读取 / 图片下载 / OCR / 推送。返回 (monitor, 推送记录, OCR 记录)。"""
    m = _make(state)
    pushed, ocr = [], []

    async def fake_push(bot, content, image_paths=None, record=True, voice=False):
        pushed.append((content, list(image_paths or []), voice))
        return True

    async def fake_pinned(uid, items=None, use_network=True):
        return pinned

    async def fake_dl(url):
        if not download_ok:
            raise RuntimeError("下载失败")
        return Path("week.png")

    async def fake_ocr(path, timeout=90.0):
        ocr.append(path)
        return True

    monkeypatch.setattr(m, "_push", fake_push)
    monkeypatch.setattr(bb, "fetch_pinned_dynamic", fake_pinned)
    monkeypatch.setattr(bb, "_download_image", fake_dl)
    monkeypatch.setattr(bb, "auto_update_schedule", fake_ocr)
    return m, pushed, ocr


class TestWeekTableSync:
    async def test_first_seen_records_baseline_without_ocr_or_push(self, monkeypatch):
        m, pushed, ocr = _setup(monkeypatch, _pinned(["a", "b", "c", "w1"]), state={})
        handled = await m._check_week_table()
        assert handled is False and pushed == [] and ocr == []
        assert m.state["pinned_pic_hashes"] == ["a", "b", "c", "w1"]
        assert m.state["week_pic_index"] == 3

    async def test_changed_schedule_slot_ocrs_once_and_never_pushes(self, monkeypatch):
        state = {"pinned_id": "p1", "pinned_pic_hashes": ["a", "b", "c", "w1"],
                 "week_pic_index": 3}
        m, pushed, ocr = _setup(monkeypatch, _pinned(["a", "b", "c", "w2"]), state)
        handled = await m._check_week_table()
        assert handled is True
        assert ocr == [Path("week.png")]
        assert pushed == [], "抓取周表只写数据，不许主动推送"
        assert m.state["last_pushed_week_pic"] == "w2"
        # 同一张图再轮询：不重复 OCR
        ocr.clear()
        await m._check_week_table()
        assert ocr == []

    async def test_unrelated_pinned_image_change_is_ignored(self, monkeypatch):
        """月度大航海礼物/立绘换了，不是周表槽位 → 不 OCR（除非公告同时到）。"""
        state = {"pinned_id": "p1",
                 "pinned_pic_hashes": ["a", "b", "c", "w1", "gift1"],
                 "week_pic_index": 3}
        m, pushed, ocr = _setup(
            monkeypatch, _pinned(["a", "b", "c", "w1", "gift2"]), state)
        await m._check_week_table()
        assert ocr == [] and pushed == []
        assert m.state["pinned_pic_hashes"][-1] == "gift2"

    async def test_announcement_syncs_current_schedule_even_without_change(self, monkeypatch):
        state = {"pinned_id": "p1", "pinned_pic_hashes": ["a", "b", "c", "w1"],
                 "week_pic_index": 3}
        m, pushed, ocr = _setup(monkeypatch, _pinned(["a", "b", "c", "w1"]), state)
        ann = {"id": "new", "text": "你好 本周周表已更新"}
        handled = await m._check_week_table(announcement=ann)
        assert handled is True and ocr == [Path("week.png")] and pushed == []
        assert m.state["last_pushed_week_pic"] == "w1"

    async def test_announcement_after_already_synced_is_noop(self, monkeypatch):
        state = {"pinned_id": "p1", "pinned_pic_hashes": ["a", "b", "c", "w1"],
                 "week_pic_index": 3, "last_pushed_week_pic": "w1"}
        m, pushed, ocr = _setup(monkeypatch, _pinned(["a", "b", "c", "w1"]), state)
        handled = await m._check_week_table(
            announcement={"id": "new", "text": "本周周表已更新"})
        assert handled is True and ocr == [] and pushed == []

    async def test_slot_shift_after_insert_uses_vision(self, monkeypatch):
        """她在图集前面插了一张图 → 周表槽位后移，视觉重找。"""
        state = {"pinned_id": "p1", "pinned_pic_hashes": ["a", "b", "c", "w1"],
                 "week_pic_index": 3}
        pinned = _pinned(["x", "a", "b", "c", "w2"])
        m, pushed, ocr = _setup(monkeypatch, pinned, state)

        async def fake_is_week(url):
            return "w2" in url

        monkeypatch.setattr(bb, "_image_is_week_table", fake_is_week)
        handled = await m._check_week_table(
            announcement={"id": "new", "text": "本周周表已更新"})
        assert handled is True and ocr == [Path("week.png")] and pushed == []
        assert m.state["week_pic_index"] == 4
        assert m.state["last_pushed_week_pic"] == "w2"

    async def test_download_failure_does_not_sync_or_push(self, monkeypatch):
        state = {"pinned_id": "p1", "pinned_pic_hashes": ["a", "b", "c", "w1"],
                 "week_pic_index": 3}
        m, pushed, ocr = _setup(
            monkeypatch, _pinned(["a", "b", "c", "w2"]), state, download_ok=False)
        handled = await m._check_week_table(
            announcement={"id": "new", "text": "本周周表已更新"})
        assert handled is False and pushed == [] and ocr == []


class TestDynamicStillPushes:
    async def test_announcement_dynamic_is_pushed_normally(self, monkeypatch):
        """周表公告是一条普通动态：静默同步之外，它自己照常推送（含配图）。"""
        m = _make({"last_dynamic_id": "old",
                   "pinned_id": "p1", "pinned_pic_hashes": ["a", "b", "c", "w1"],
                   "week_pic_index": 3})
        pushed, ocr = [], []

        async def fake_push(bot, content, image_paths=None, record=True, voice=False):
            pushed.append((content, list(image_paths or [])))
            return True

        async def _dyn():
            return {"id": "new", "text": "本周周表已更新",
                    "image_urls": ["https://i0.hdslb.com/bfs/new_dyn/post-new.png"],
                    "is_repost": False, "is_live_notice": False}

        async def fake_pinned(uid, items=None, use_network=True):
            return _pinned(["a", "b", "c", "w2"])

        async def fake_dl(url):
            return Path("week.png")

        async def fake_ocr(path, timeout=90.0):
            ocr.append(path)
            return True

        monkeypatch.setattr(m, "_push", fake_push)
        monkeypatch.setattr(m, "_fetch_latest_dynamic", _dyn)
        monkeypatch.setattr(bb, "fetch_pinned_dynamic", fake_pinned)
        monkeypatch.setattr(bb, "_download_image", fake_dl)
        monkeypatch.setattr(bb, "auto_update_schedule", fake_ocr)

        await m._check_dynamic(FakeBot())
        assert ocr == [Path("week.png")]          # 置顶周表静默同步了
        assert len(pushed) == 1                   # 公告动态本身仍推送
        assert "周表已更新" in pushed[0][0]
        assert m.state["last_dynamic_id"] == "new"

    async def test_plain_dynamic_still_pushes_normally(self, monkeypatch):
        m = _make({"last_dynamic_id": "old"})

        async def _dyn():
            return {"id": "new", "text": "普通动态", "image_urls": [],
                    "is_repost": False, "is_live_notice": False}

        async def fake_pinned(uid, items=None, use_network=True):
            return None

        monkeypatch.setattr(m, "_fetch_latest_dynamic", _dyn)
        monkeypatch.setattr(bb, "fetch_pinned_dynamic", fake_pinned)
        monkeypatch.setattr(m, "_format_dynamic_push", lambda t: f"通知:{t}")
        pushed = []

        async def fake_push(bot, content, image_paths=None, record=True, voice=False):
            pushed.append(content)

        monkeypatch.setattr(m, "_push", fake_push)
        await m._check_dynamic(FakeBot())
        assert pushed == ["通知:普通动态"]


class TestWeekTableHelpers:
    def test_pic_hash_ignores_host_and_extension(self):
        assert bb._pic_hash("http://i0.hdslb.com/bfs/new_dyn/abc123.png") == "abc123"
        assert bb._pic_hash("https://i1.hdslb.com/bfs/new_dyn/abc123.jpg?x=1") == "abc123"

    def test_announcement_pattern(self):
        assert bb.is_week_table_announcement("你好 本周周表已更新[UPOWER_1_emm]")
        assert bb.is_week_table_announcement("这周的直播安排更新了")
        assert not bb.is_week_table_announcement("今天出去吃饭")
        assert not bb.is_week_table_announcement("周表真好看")

    def test_find_pinned_item_requires_tag(self):
        items = [
            {"id_str": "1", "modules": {"module_tag": None}},
            {"id_str": "2", "modules": {"module_tag": {"text": "置顶"}}},
        ]
        assert bb._find_pinned_item(items)["id_str"] == "2"
        assert bb._find_pinned_item(items[:1]) is None
