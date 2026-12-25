"""理解前置的最小单测：解析/状态写回/查询路由/卡片渲染。"""
import json
from types import SimpleNamespace

from src.plugins.chatbot import preunderstanding as pre
from src.plugins.chatbot import session_memory as sm
from src.plugins.chatbot.retrieval_context import RetrievalContext
from src.plugins.chatbot.turn_understanding import TurnUnderstanding


class _Resp:
    model = "fake-model"
    usage = None

    def __init__(self, text):
        self.choices = [SimpleNamespace(message=SimpleNamespace(content=text))]


class _Client:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.calls.append(kwargs)
        return _Resp(self.replies.pop(0))


def _payload(**updates):
    base = {
        "topic": "问做题龙是什么", "topic_changed": True, "new_event": None, "mood": None,
        "entities": ["做题龙"], "speech_act": "literal_question", "target": "",
        "scene": "", "proposition": "用户问灰泽满知不知道做题龙", "pragmatic_note": "",
        "implied_stance": "", "pragmatic_confidence": 0.0, "expanded_query": None,
        "task": "回答用户对做题龙的提问", "scope": "conversation",
        "asks_personal_choice": False,
        "understanding": {"focus": "general", "focus_text": "问做题龙这个词",
                          "request": "解释做题龙", "exclusions": [], "premises": [],
                          "third_parties": []},
        "lookup": [], "evidence": [], "unknowns": [],
    }
    base.update(updates)
    return base


async def test_understand_turn_parses_and_updates_session_state():
    client = _Client(json.dumps(_payload(new_event="用户问做题龙是什么"), ensure_ascii=False))
    out, meta = await pre.understand_turn("u1", "知道什么是做题龙吗", "用户：之前聊过考试", client, debug=True)
    assert out == "知道什么是做题龙吗"
    assert meta["_u"] and meta["_u_ok"]
    assert isinstance(meta["understanding"], TurnUnderstanding)
    assert meta["task"] == "回答用户对做题龙的提问"
    assert sm.get_session("u1")["topic"] == "问做题龙是什么"
    assert "用户问做题龙是什么" in sm.get_session("u1")["events"]


async def test_prompt_states_qq_scene_and_includes_group_context():
    group_client = _Client(json.dumps(_payload(), ensure_ascii=False))
    await pre.understand_turn("g1", "你好", "", group_client, debug=True,
                              is_group=True, group_addressed=False,
                              group_note="在场成员：甲、乙。群内近况：聊新游戏")
    prompt = group_client.calls[0]["messages"][0]["content"]
    assert "QQ 群聊场景（多人在场）" in prompt
    assert "没有人点名" in prompt
    assert "不要把话题理解成关于她" in prompt
    assert "在场成员：甲、乙。群内近况：聊新游戏" in prompt
    assert "QQ 私聊一对一还是 QQ 群聊多人在场" in prompt
    private_client = _Client(json.dumps(_payload(), ensure_ascii=False))
    await pre.understand_turn("u1", "你好", "", private_client, debug=True)
    private_prompt = private_client.calls[0]["messages"][0]["content"]
    assert "QQ 私聊场景（一对一）" in private_prompt
    assert "（私聊，无群聊现场）" in private_prompt


async def test_entity_lookup_uses_wiki_first_and_integrates_second_round(monkeypatch):
    first = json.dumps(_payload(lookup=[{"query": "做题龙", "kind": "entity"}]), ensure_ascii=False)
    final = json.dumps(_payload(
        lookup=[],
        evidence=[{"text": "做题龙是做题家/做题区衍生的网络梗", "source": "萌娘百科"}]),
        ensure_ascii=False)
    client = _Client(first, final)

    async def wiki_hit(term):
        return {"title": term, "extract": "做题龙是「做题家」衍生的网络梗", "resolved": term}

    async def fail_web(q):
        raise AssertionError("wiki 命中时不应再联网")

    monkeypatch.setattr(pre.wiki_lookup, "lookup", wiki_hit)
    monkeypatch.setattr(pre.web_lookup, "search_evidence", fail_web)
    _, meta = await pre.understand_turn("u1", "知道什么是做题龙吗", "", client, debug=True)
    assert meta["_u_ok"]
    assert meta["lookup_results"][0]["source"] == "萌娘百科"
    assert meta["evidence"][0]["source"] == "萌娘百科"
    assert len(client.calls) == 2
    assert "做题龙是「做题家」衍生的网络梗" in client.calls[1]["messages"][-1]["content"]


async def test_lookup_falls_back_to_web_and_never_queries_invisible_terms(monkeypatch):
    first = json.dumps(_payload(lookup=[
        {"query": "不存在于原话", "kind": "fact"},
        {"query": "最近新闻", "kind": "fact"},
    ], unknowns=[]), ensure_ascii=False)
    final = json.dumps(_payload(lookup=[], unknowns=["最近新闻没查到"]), ensure_ascii=False)
    client = _Client(first, final)

    async def no_wiki(term):
        return None

    async def web(q):
        assert q == "最近新闻"
        return {"可查": True, "内容": "没有可靠结果", "来源": []}

    monkeypatch.setattr(pre.wiki_lookup, "lookup", no_wiki)
    monkeypatch.setattr(pre.web_lookup, "enabled", lambda: True)
    monkeypatch.setattr(pre.web_lookup, "search_evidence", web)
    _, meta = await pre.understand_turn("u1", "最近新闻讲讲", "", client, debug=True)
    results = {r["query"]: r for r in meta["lookup_results"]}
    assert "error" in results["不存在于原话"]
    assert results["最近新闻"]["source"] == "联网"
    assert meta["unknowns"] == ["最近新闻没查到"]


async def test_bad_response_degrades_to_empty_meta_without_raising():
    client = _Client("not json", "still not json")
    out, meta = await pre.understand_turn("u1", "在吗", "", client, debug=True)
    assert out == "在吗"
    assert meta == {"_u": True, "_u_ok": False}


def test_render_card_mentions_fields_without_reply_advice():
    meta = _payload(
        pragmatic_note="不是字面陈述", implied_stance="试探、撒娇", pragmatic_confidence=0.8,
        speech_act="tease",
        lookup_results=[], lookup=[],
        evidence=[{"text": "做题龙是网络梗", "source": "萌娘百科"}], unknowns=["出处未定"],
    )
    meta["understanding"] = TurnUnderstanding(
        focus=pre.parse_understanding(_payload()["understanding"], "x", "").focus,
        focus_text="问做题龙这个词", request="解释做题龙", exclusions=(), premises=(),
        third_parties=())
    meta["_u_ok"] = True
    card = pre.render_card(meta)
    assert "实际需求：解释做题龙" in card
    assert "言外之意（推测）：不是字面陈述" in card
    assert "对方态度（推测）：试探、撒娇" in card
    assert "反应参考" not in card and "语气倾向" not in card
    assert "检索核实：做题龙是网络梗（萌娘百科）" in card
    assert "仍未知：出处未定" in card
    assert "不写灰泽满该怎么反应" in pre.PROMPT
    assert "不要写灰泽满该怎么回" in pre.PROMPT


def test_from_probe_reads_understanding_extras():
    from src.plugins.chatbot.retrieval_context import MATERIAL_SOURCES, RetrievalContext
    meta = _payload()
    meta["understanding"] = pre.parse_understanding(meta["understanding"], "知道什么是做题龙吗", "")
    ctx = RetrievalContext.from_probe("知道什么是做题龙吗", "知道什么是做题龙吗", "", meta)
    assert ctx.response_task == "回答用户对做题龙的提问"
    assert ctx.response_scope == "conversation"
    assert set(ctx.needs) == set(MATERIAL_SOURCES)
    assert isinstance(ctx.understanding, TurnUnderstanding)


async def test_core_uses_preunderstanding_when_enabled(monkeypatch):
    from src.plugins.chatbot import core

    monkeypatch.setenv("PREUNDERSTANDING", "1")
    monkeypatch.setenv("MEMORY_V2_INJECT", "0")
    user_msg = "知道什么是做题龙吗"
    meta = pre._normalize(_payload(
        evidence=[{"text": "做题龙是做题家/做题区衍生的网络梗", "source": "萌娘百科"}],
    ), user_msg, "")
    meta.update({"_u": True, "_u_ok": True, "lookup_results": []})

    async def fake_understand(uid, msg, hist, client, debug=False, **kwargs):
        return (msg, meta)

    async def unexpected_probe(*args, **kwargs):
        raise AssertionError("启用理解前置后不应再调用旧 probe_session")

    seen = {}

    async def fake_retrieve(raw, resolved, history, *clients, context=None, u_ready=False, **kwargs):
        seen["context"] = context
        seen["u_ready"] = u_ready
        return {"fused_items": [], "preference_items": [], "core_stories": [],
                "denied_terms": set(), "approved_terms": set(), "context": context,
                "same_request": None, "reminder": None, "l3": {}, "selection_trace": {}}

    async def fake_reply(messages):
        seen["msgs"] = messages
        return "做题龙就是个网络梗"

    async def _anoop(*a, **k):
        return None

    def _noop(*a, **k):
        return None

    monkeypatch.setattr(pre, "understand_turn", fake_understand)
    monkeypatch.setattr(core, "probe_session", unexpected_probe)
    monkeypatch.setattr(core, "gather_retrieval", fake_retrieve)
    monkeypatch.setattr(core, "generate_reply", fake_reply)
    monkeypatch.setattr(core, "get_user_history", lambda uid: [])
    monkeypatch.setattr(core, "get_user_history_timed", lambda uid: [])
    monkeypatch.setattr(core, "get_last_turn_gap_seconds", lambda uid: None)
    monkeypatch.setattr(core, "append_user_history", _noop)
    monkeypatch.setattr(core, "update_memory_v2_shadow_task", _anoop)
    monkeypatch.setattr(core, "spawn", lambda coro: coro.close())
    monkeypatch.setattr(core.self_speech, "enabled", lambda: False)
    monkeypatch.setattr(core.event_memory, "retrieve", _anoop)
    monkeypatch.setattr(core.context_probe, "get_now_context", lambda city="": "")
    monkeypatch.setattr(core.context_probe, "warm_weather", _anoop)
    monkeypatch.setattr(core, "_weather_city_for", lambda uid: "")
    monkeypatch.setattr(core, "_user_name_for", lambda uid: "")
    monkeypatch.setattr(core, "load_schedule", lambda: {})
    out = await core.handle_chat("u_pre", user_msg)
    assert out == "做题龙就是个网络梗"
    assert seen["u_ready"] is True
    ctx = seen["context"]
    assert isinstance(ctx, RetrievalContext)
    assert ctx.response_task == "回答用户对做题龙的提问"
    assert ctx.understanding is not None
    contents = "\n".join(m.get("content", "") for m in seen["msgs"])
    assert "【供灰泽满回复的对话理解】" in contents and "实际需求：解释做题龙" in contents
    assert "【这批消息的归纳】" not in contents
    assert "【用户这条消息的语境】" not in contents


async def test_classify_l3_without_understanding_drops_old_task_and_search_prompt():
    from src.plugins.chatbot import routing
    from src.plugins.chatbot.retrieval_context import RetrievalContext
    captured = {}

    class _C:
        class chat:
            class completions:
                @staticmethod
                async def create(**kw):
                    captured["prompt"] = kw["messages"][0]["content"]
                    return _Resp(json.dumps({"behavior": None, "same_request": {"what": "", "count": 1},
                                             "reminder": None}))

    ctx = RetrievalContext("知道什么是做题龙吗", history="")
    res = await routing.classify_l3(_C(), "知道什么是做题龙吗", "", [], context=ctx, include_understanding=False)
    assert "本轮任务与回答范围" not in captured["prompt"]
    assert '"task":' not in captured["prompt"]
    assert "公开事实核实" not in captured["prompt"]
    assert res["classification_ok"] is True
    assert "needs_ok" not in res and "understanding" not in res


async def test_understand_turn_sends_images_and_reads_image_notes():
    payload = _payload(
        task="判断对方发来的角色图是什么意思", scope="conversation",
        images=[{"index": 1, "content": "一个灰发二次元女孩举着牌子，牌子上写着“哼”",
                 "meaning": "对方发角色图来逗她/分享表情"}],
        understanding={"focus": "user", "focus_text": "对方发来一张角色图",
                       "request": "对这张图接话", "exclusions": [], "premises": [],
                       "third_parties": []},
    )
    client = _Client(json.dumps(payload, ensure_ascii=False))
    out, meta = await pre.understand_turn(
        "u1", "这是谁", "", client, debug=True, images=["data:image/jpeg;base64,AAAA"])
    content = client.calls[0]["messages"][0]["content"]
    assert isinstance(content, list)
    assert content[0]["type"] == "text" and "本轮图片" in content[0]["text"] and "共 1 张" in content[0]["text"]
    assert content[1] == {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}
    assert meta["images"][0]["content"].startswith("一个灰发二次元女孩")
    assert meta["images"][0]["meaning"] == "对方发角色图来逗她/分享表情"
    card = pre.render_card(meta)
    assert "图片1：一个灰发二次元女孩举着牌子" in card
    assert "（在本轮：对方发角色图来逗她/分享表情）" in card


async def test_image_only_message_understands_image_without_text():
    client = _Client(json.dumps(_payload(
        images=[{"index": 1, "content": "一张小猫表情包", "meaning": "表达困了"},
                 ], task="接住对方的猫图", understanding={
            "focus": "user", "focus_text": "对方发来表情包", "request": "接住这个表情",
            "exclusions": [], "premises": [], "third_parties": []}), ensure_ascii=False))
    out, meta = await pre.understand_turn("u1", "", "", client, debug=True,
                                          images=["data:image/jpeg;base64,AAAA"],
                                          display_text="[图1]")
    assert out == ""
    assert meta["_u_ok"] and meta["images"][0]["meaning"] == "表达困了"
    prompt = client.calls[0]["messages"][0]["content"][0]["text"]
    assert "[图1]" in prompt and "本轮图片" in prompt


async def test_core_replaces_image_placeholders_with_understanding_notes(monkeypatch):
    from src.plugins.chatbot import core, config as cfg

    monkeypatch.setenv("PREUNDERSTANDING", "1")
    monkeypatch.setenv("MEMORY_V2_INJECT", "0")
    monkeypatch.setenv("INJECTION_V3", "0")
    monkeypatch.setattr(cfg, "get_vision_client", lambda: object())
    meta = pre._normalize(_payload(
        images=[{"index": 1, "content": "一只橘猫趴在键盘上", "meaning": "分享猫图/表情包"}],
        task="接住对方的猫图", understanding={
            "focus": "user", "focus_text": "对方发来一张猫图", "request": "回应猫图",
            "exclusions": [], "premises": [], "third_parties": []}), "[图1]", "")
    meta.update({"_u": True, "_u_ok": True, "lookup_results": []})
    seen = {}

    async def fake_understand(uid, msg, hist, client, debug=False, **kwargs):
        seen["images"] = kwargs.get("images")
        seen["display"] = kwargs.get("display_text")
        return (msg, meta)

    async def fake_retrieve(raw, resolved, history, *clients, context=None, u_ready=False, **kwargs):
        return {"fused_items": [], "preference_items": [], "core_stories": [],
                "denied_terms": set(), "approved_terms": set(), "context": context,
                "same_request": None, "reminder": None, "l3": {}, "selection_trace": {}}

    async def fake_reply(messages):
        seen["msgs"] = messages
        return "好猫"

    async def _anoop(*a, **k):
        return None

    def _noop(*a, **k):
        return None

    monkeypatch.setattr(pre, "understand_turn", fake_understand)
    monkeypatch.setattr(core, "gather_retrieval", fake_retrieve)
    monkeypatch.setattr(core, "generate_reply", fake_reply)
    monkeypatch.setattr(core, "get_user_history", lambda uid: [])
    monkeypatch.setattr(core, "get_user_history_timed", lambda uid: [])
    monkeypatch.setattr(core, "get_last_turn_gap_seconds", lambda uid: None)
    monkeypatch.setattr(core, "append_user_history", _noop)
    monkeypatch.setattr(core, "update_memory_v2_shadow_task", _anoop)
    monkeypatch.setattr(core, "spawn", lambda coro: coro.close())
    monkeypatch.setattr(core.self_speech, "enabled", lambda: False)
    monkeypatch.setattr(core.event_memory, "retrieve", _anoop)
    monkeypatch.setattr(core.context_probe, "get_now_context", lambda city="": "")
    monkeypatch.setattr(core.context_probe, "warm_weather", _anoop)
    monkeypatch.setattr(core, "_weather_city_for", lambda uid: "")
    monkeypatch.setattr(core, "_user_name_for", lambda uid: "")
    monkeypatch.setattr(core, "load_schedule", lambda: {})
    out = await core.handle_chat("u_img", "", user_transcript="[图1]",
                                 timed_user_transcript="[图1]",
                                 image_inputs=["data:image/jpeg;base64,AAAA"])
    assert out == "好猫"
    assert seen["images"] == ["data:image/jpeg;base64,AAAA"]
    assert seen["display"] == "[图1]"
    last = seen["msgs"][-1]["content"]
    assert "[图片：一只橘猫趴在键盘上]" in last
    contents = "\n".join(m.get("content", "") for m in seen["msgs"])
    assert "图片1：一只橘猫趴在键盘上（在本轮：分享猫图/表情包）" in contents
