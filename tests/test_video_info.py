# -*- coding: utf-8 -*-
"""B站视频资料包：链接识别、弹幕/热评整理、缓存、AUX 摘要与失败兜底。"""
from types import SimpleNamespace

import pytest

from src.plugins.chatbot import video_info

CARD_TEXT = ("[对方分享了一张卡片：哔哩哔哩「纸飞机能飞多远」 "
             "链接：https://b23.tv/abc123]")

_INFO = {
    "bvid": "BV0000000000",
    "title": "纸飞机能飞多远",
    "owner": "测试创作者",
    "duration": "3:14",
    "tname": "生活",
    "desc": "-",
    "tags": ["情感", "生活记录"],
    "stat": {"view": 120000, "like": 2345, "coin": 123, "favorite": 456, "reply": 789},
    "danmaku_texts": ["难说", "难说", "难说", "纸张太厚了", "飞到桌子下面了", "试飞结束"],
    "danmaku_count": 6,
    "comments": ["[1234赞] 热评：机翼角度影响距离", "[567赞] 建议换轻一些的纸"],
}


@pytest.fixture
def isolated_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(video_info, "CACHE_FILE", tmp_path / "video_cache.json")
    monkeypatch.setattr(video_info, "_cache", None)
    video_info._inflight.clear()
    yield
    video_info._inflight.clear()


class TestLinkExtraction:
    def test_finds_b23_link_in_card_text(self):
        assert video_info.find_video_url(CARD_TEXT) == "https://b23.tv/abc123"

    def test_finds_bilibili_bv_link_with_query(self):
        url = video_info.find_video_url("看这个 https://www.bilibili.com/video/BV0000000000?p=1 哈哈")
        assert url.startswith("https://www.bilibili.com/video/BV0000000000")

    def test_no_link_returns_empty(self):
        assert video_info.find_video_url("今天吃什么") == ""
        assert video_info.find_video_url("") == ""


class TestDanmakuAndComments:
    def test_parse_danmaku_unescapes_entities(self):
        xml = '<i><d p="1">难说</d><d p="2">哈哈哈 &amp; 好活</d></i>'
        assert video_info._parse_danmaku(xml) == ["难说", "哈哈哈 & 好活"]

    def test_highlights_keep_repeated_and_spread_samples(self):
        texts = ["难说"] * 3 + ["？？？", "哈哈哈 & 好活", "飞到桌子下面了"]
        repeated, picks = video_info._danmaku_highlights(texts)
        assert any("难说(3次)" in item for item in repeated)
        assert picks and "难说" not in picks

    def test_comments_sorted_by_like_and_flattened(self):
        replies = [
            {"like": 5, "content": {"message": "低赞"}},
            {"like": 10020, "content": {"message": "高赞\n评论"}},
        ]
        out = video_info._pick_comments(replies)
        assert out[0].startswith("[1万赞]") and "高赞 评论" in out[0]

    def test_raw_block_has_core_sections(self):
        raw = video_info._raw_block(_INFO)
        assert "标题：纸飞机能飞多远" in raw
        assert "UP主：测试创作者" in raw and "时长：3:14" in raw
        assert "标签：情感、生活记录" in raw
        assert "弹幕高频" in raw and "难说(3次)" in raw
        assert "弹幕摘录" in raw and "热评" in raw
        assert "简介" not in raw  # 简介是 "-" 时不注入噪音


class TestEnrichAndCache:
    @pytest.mark.asyncio
    async def test_enrich_fetches_summarizes_and_hits_cache(self, isolated_cache, monkeypatch):
        calls = {"fetch": 0}

        async def fake_fetch(_url):
            calls["fetch"] += 1
            return dict(_INFO)

        async def fake_summary(_raw):
            return "从弹幕和热评看，大家在讨论纸飞机的飞行距离。"

        monkeypatch.setattr(video_info, "enabled", lambda: True)
        monkeypatch.setattr(video_info, "_summary_enabled", lambda: True)
        monkeypatch.setattr(video_info, "_fetch_raw", fake_fetch)
        monkeypatch.setattr(video_info, "_summarize", fake_summary)

        context = await video_info.enrich_text(CARD_TEXT)
        assert "B站视频资料" in context and "大概内容" in context
        assert "纸飞机能飞多远" in context and "弹幕摘录" in context
        assert video_info.CACHE_FILE.exists()

        again = await video_info.enrich_text(CARD_TEXT)
        assert again == context
        assert calls["fetch"] == 1

    @pytest.mark.asyncio
    async def test_summary_failure_falls_back_to_raw(self, isolated_cache, monkeypatch):
        async def fake_fetch(_url):
            return dict(_INFO)

        async def fake_summary(_raw):
            return ""

        monkeypatch.setattr(video_info, "enabled", lambda: True)
        monkeypatch.setattr(video_info, "_summary_enabled", lambda: True)
        monkeypatch.setattr(video_info, "_fetch_raw", fake_fetch)
        monkeypatch.setattr(video_info, "_summarize", fake_summary)

        context = await video_info.enrich_text(CARD_TEXT)
        assert "标题：纸飞机能飞多远" in context
        assert "大概内容" not in context

    @pytest.mark.asyncio
    async def test_no_link_does_no_work(self, isolated_cache, monkeypatch):
        async def fail_fetch(_url):
            raise AssertionError("不应该发请求")

        monkeypatch.setattr(video_info, "enabled", lambda: True)
        monkeypatch.setattr(video_info, "_fetch_raw", fail_fetch)
        assert await video_info.enrich_text("普通聊天") == ""

    @pytest.mark.asyncio
    async def test_fetch_failure_returns_empty(self, isolated_cache, monkeypatch):
        async def boom(_url):
            raise RuntimeError("network down")

        monkeypatch.setattr(video_info, "enabled", lambda: True)
        monkeypatch.setattr(video_info, "_summary_enabled", lambda: False)
        monkeypatch.setattr(video_info, "_fetch_raw", boom)
        assert await video_info.enrich_text("https://b23.tv/abc") == ""

    @pytest.mark.asyncio
    async def test_disabled_skips_everything(self, isolated_cache, monkeypatch):
        monkeypatch.setattr(video_info, "enabled", lambda: False)
        assert await video_info.enrich_text(CARD_TEXT) == ""


class TestAuxSummary:
    @pytest.mark.asyncio
    async def test_summarize_uses_aux_client_and_model(self, monkeypatch):
        seen = {}

        class FakeCompletions:
            async def create(self, **kwargs):
                seen.update(kwargs)
                return SimpleNamespace(
                    model="aux-model", usage=None,
                    choices=[SimpleNamespace(message=SimpleNamespace(content=" 大概内容\n测试 "))])

        client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        monkeypatch.setattr(video_info, "aux_clients_or", lambda fallback: (client, None))
        monkeypatch.setattr(video_info, "aux_model", lambda main: "aux-x")
        monkeypatch.setattr(video_info, "log_cache_usage", lambda *a, **k: None)

        out = await video_info._summarize("资料")
        assert out == "大概内容 测试"
        assert seen["model"] == "aux-x"
        assert seen["messages"][-1]["content"] == "资料"


class TestInjection:
    def test_build_message_list_injects_video_context_before_user_turn(self):
        from src.plugins.chatbot import core
        video_context = "【B站视频资料】测试资料包"
        msgs = core.build_message_list("看这个", [], [], video_context=video_context)
        assert any(m["role"] == "system" and video_context in m["content"] for m in msgs)
        assert msgs[-1]["role"] == "user"

    def test_no_video_context_injects_nothing(self):
        from src.plugins.chatbot import core
        msgs = core.build_message_list("看这个", [], [])
        assert not any("【B站视频资料】" in str(m.get("content")) for m in msgs)
