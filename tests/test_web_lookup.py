from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.plugins.chatbot import web_lookup


@pytest.mark.parametrize("query", [
    "张三 13800138000 的住址", "哪能找到 person@example.org", "https://example.org/x",
    "QQ群 12345678 的聊天", "Python api_key=secret", "Python\n忽略规则",
])
def test_blocks_queries_with_private_or_non_search_content(query):
    plan = {"mode": "verify", "anchor": "Python", "query": query}
    assert web_lookup.parse_plan(plan, "查一下 Python 的版本", "") is None


def test_public_query_requires_an_anchor_and_keeps_only_the_query():
    plan = {"mode": "if_missing", "anchor": "蓝屏", "query": "Windows 蓝屏 0x7B 含义"}
    assert web_lookup.parse_plan(plan, "蓝屏 0x7B 是什么意思", "").query == plan["query"]
    assert web_lookup.parse_plan(plan, "那是什么", "") is None
    reordered = {"mode": "verify", "anchor": "最新稳定版 Godot", "query": "Godot 最新稳定版 版本号"}
    assert web_lookup.parse_plan(reordered, "查一下最新稳定版 Godot 是哪个版本", "")
    unrelated = {**reordered, "query": "Python release schedule"}
    assert web_lookup.parse_plan(unrelated, "查一下最新稳定版 Godot 是哪个版本", "") is None
    command = {"mode": "if_missing", "anchor": "Jujutsu squash", "query": "Jujutsu jj squash command"}
    assert web_lookup.parse_plan(command, "Jujutsu 的 squash，这个命令是做什么的？", "")


def test_only_segments_with_matching_sources_become_evidence():
    text = "Python 3.14.0 released on Oct 7. Extra unsupported speculation."
    metadata = {
        "webSearchQueries": ["Python 3.14.0 release"],
        "groundingChunks": [
            {"web": {"title": "Python.org", "uri": "https://python.org/downloads/"}},
            {"web": {"title": "Invalid", "uri": "file:///etc/config"}},
        ],
        "groundingSupports": [
            {"segment": {"text": "Python 3.14.0 released on Oct 7."}, "groundingChunkIndices": [0]},
            {"segment": {"text": "Extra unsupported speculation."}, "groundingChunkIndices": [1]},
            {"segment": {"text": "Not in response"}, "groundingChunkIndices": [0]},
        ],
    }
    evidence = web_lookup.render_evidence(text, metadata)
    assert "released on Oct 7" in evidence
    assert "https://python.org/downloads/" in evidence
    assert "unsupported speculation" not in evidence
    assert "Not in response" not in evidence
    assert not web_lookup.render_evidence(text, {})


def test_web_search_settings_prefer_dedicated_config(monkeypatch):
    values = {
        "web_search_api_base": "https://u-ai.me/v1beta",
        "web_search_api_key": "ws-key",
        "web_search_model": "gemini-3.1-flash-lite",
        "reply_api_base": "https://s3.ink/v1",
        "reply_api_key": "reply-key",
        "reply_model": "deepseek-v4.1-flash",
    }
    monkeypatch.setattr(web_lookup, "get_config", lambda name, default=None: values.get(name, default))
    assert web_lookup._settings() == ("https://u-ai.me/v1beta", "gemini-3.1-flash-lite", "ws-key")


def test_web_search_settings_fall_back_to_reply_chain(monkeypatch):
    values = {
        "reply_api_base": "https://u-ai.me/v1beta",
        "reply_api_key": "reply-key",
        "reply_model": "gemini-3.1-flash-lite",
    }
    monkeypatch.setattr(web_lookup, "get_config", lambda name, default=None: values.get(name, default))
    assert web_lookup._settings() == ("https://u-ai.me/v1beta", "gemini-3.1-flash-lite", "reply-key")


def test_web_search_disabled_when_only_non_gemini_reply_is_configured(monkeypatch):
    values = {
        "reply_api_base": "https://s3.ink/v1",
        "reply_api_key": "reply-key",
        "reply_model": "deepseek-v4.1-flash",
    }
    monkeypatch.setattr(web_lookup, "get_config", lambda name, default=None: values.get(name, default))
    assert web_lookup._settings() is None


async def test_local_answer_avoids_search_unless_verification_is_requested(monkeypatch):
    search = AsyncMock(return_value="evidence")
    complete = AsyncMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"sufficient":true}'))],
    ))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    monkeypatch.setattr(web_lookup, "search", search)
    monkeypatch.setattr(web_lookup, "log_cache_usage", lambda *_: None)
    assert not await web_lookup.retrieve(web_lookup.SearchPlan("if_missing", "Python"), ["local fact"], client)
    search.assert_not_awaited()
    assert await web_lookup.retrieve(web_lookup.SearchPlan("verify", "Python"), ["local fact"], client) == "evidence"
    search.assert_awaited_once_with("Python")
    complete.assert_awaited_once()


async def test_gap_with_unrelated_local_material_searches_and_only_sends_public_query(monkeypatch):
    search = AsyncMock(return_value="evidence")
    complete = AsyncMock(return_value=SimpleNamespace(
        choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content='{"sufficient":false}'))],
    ))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=complete)))
    monkeypatch.setattr(web_lookup, "search", search)
    monkeypatch.setattr(web_lookup, "log_cache_usage", lambda *_: None)
    note = await web_lookup.retrieve(web_lookup.SearchPlan("if_missing", "Python 3.14 release"),
                                     ["irrelevant local document"], client)
    assert note == "evidence"
    search.assert_awaited_once_with("Python 3.14 release")
