"""加载一次插件，每个用例使用独立的记忆、日志、平台状态和缓存。"""
import os
import sys
from pathlib import Path

import httpx
import nonebot
import pytest
from nonebot.adapters.onebot.v11 import Adapter as ONEBOT_V11Adapter

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 插件导入时即注册驱动钩子。跳过 .env.prod，避免本机密钥和模型路由进入单元测试。
for flag in ("INJECTION_V3", "RECALL_TOOLS", "TOOL_PROBE", "AUX_CHAIN", "PREUNDERSTANDING"):
    os.environ.setdefault(flag, "0")
nonebot.init(
    _env_file=(PROJECT_ROOT / ".env.test",),
    openai_api_key="test-only", zhipu_api_key="test-only",
    openai_api_base="https://example.invalid/v1",
)
nonebot.get_driver().register_adapter(ONEBOT_V11Adapter)
nonebot.load_plugins("src/plugins")


@pytest.fixture(autouse=True)
def _isolate_local_stores(tmp_path, monkeypatch):
    from src.plugins.chatbot import (
        bili_bridge, chatlog, config, context_probe, core, daily_memory, event_memory,
        group_memory, memory, memory_v2, self_speech, session_memory, stickers,
        voice, weibo_bridge, wiki_lookup, repeat_guard,
    )

    monkeypatch.setattr(repeat_guard, "_users", {})
    # 只封真实传输层。用例仍可通过 MockTransport 或自己的客户端测试请求与响应。
    async def reject_network(self, request):
        raise httpx.ConnectError("单元测试禁止外部请求", request=request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", reject_network)

    # 旧单文件和新分目录必须一起换，避免首次访问触发真实数据迁移。
    paths = (
        (memory, "MEMORY_DIR", "short_term"),
        (memory, "MEMORY_FILE", "short_term.json"),
        (session_memory, "SESSION_DIR", "session"),
        (session_memory, "SESSION_MEMORY_FILE", "session.json"),
        (session_memory, "ACTION_LOG_FILE", "action_log.jsonl"),
        (group_memory, "GROUP_MEMORY_FILE", "groups.json"),
        (event_memory, "EVENT_DIR", "events"),
        (chatlog, "LOG_DIR", "chat_log"),
        (config, "USAGE_LOG_FILE", "llm_usage.jsonl"),
        (stickers, "STICKER_LOG", "sticker_log.jsonl"),
        (stickers, "_GROUP_VEC_PATH", "sticker_group_vectors.json"),
        (bili_bridge, "BILI_STATE_FILE", "bili_state.json"),
        (context_probe, "BILI_STATE_FILE", "bili_state.json"),
        (weibo_bridge, "WEIBO_STATE_FILE", "weibo_state.json"),
        (weibo_bridge, "_COOKIE_JAR_FILE", "weibo_cookies.json"),
        (voice, "VOICE_CACHE_DIR", "voice_cache"),
        (wiki_lookup, "WIKI_CACHE_FILE", "wiki_cache.json"),
    )
    for module, name, relative in paths:
        monkeypatch.setattr(module, name, tmp_path / relative)
    for module in (memory, session_memory, chatlog):
        monkeypatch.setattr(module, "_migrated", False)

    monkeypatch.setattr(self_speech, "_CACHE_PATH", str(tmp_path / "self_speech_cache.json"))
    monkeypatch.setattr(self_speech, "_CACHE", {})
    monkeypatch.setattr(self_speech, "_CACHE_LOADED", False)
    monkeypatch.setattr(daily_memory, "_DEFAULT_STORE", daily_memory.DailyStore(tmp_path / "daily"))
    monkeypatch.setattr(core, "_MEMORY_V2_STORE", memory_v2.ShadowMemoryStore(
        state_file=tmp_path / "memory_v2_shadow.json",
        audit_file=tmp_path / "memory_v2_audit.jsonl",
    ))
