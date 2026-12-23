"""使用虚构输入模拟提取和复核都犯错，不使用线上账户。"""
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.plugins.chatbot import context_probe, core, daily_memory, event_memory, memory_v2, need_triggers

NOW = datetime(2026, 1, 2, 12, 0)
FACT = dict(kind="fact", key="work_preparing", value="用户正在准备考试", explicit=True,
            confidence=0.95, temporal_scope="current")
DENIAL = "那是在梦里\n现实中没考试呀"


def client_for(*payloads):
    client = AsyncMock()
    client.chat.completions.create.side_effect = [
        p if isinstance(p, Exception) else SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content=json.dumps(p, ensure_ascii=False)))])
        for p in payloads]
    return client


async def extract(client, text, reply="好", **kwargs):
    return await memory_v2.extract_and_ingest(
        client=client, model="fake", store=core._MEMORY_V2_STORE, user_id="111", session_id="one",
        observed_at=NOW, user_text=text, assistant_text=reply, **kwargs)


def seed(value=FACT["value"], key=FACT["key"], scope="current"):
    return core._MEMORY_V2_STORE.ingest("111", [dict(FACT, value=value, key=key, temporal_scope=scope)],
        source=dict(user_text=value, session_id="old"), now=NOW-timedelta(days=1))[0]


def approved(*quotes):
    return {"supported": [{"index": i, "quote": q} for i, q in enumerate(quotes)]}


def candidates():
    return dict(items=[FACT], daily=[{"text": "深夜还在复习，睡得很晚"}],
                events=[dict(subject="user", source="user_told", what="用户正在准备考试", status="ongoing")])


@pytest.mark.parametrize("text,quote", [
    ("昨晚做了一个梦\n梦到考试前忘带文具", "考试"),
    ("如果我正在准备考试，你会怎么办", "我正在准备考试"),
    ("朋友说：我正在准备考试", "我正在准备考试"),
    ("我什么时候说我正在准备考试了？", "我正在准备考试"),
    ("谁说我正在准备考试了", "我正在准备考试"),
    ("在游戏里我正在准备考试", "我正在准备考试"),
    ("这说的是什么呀", "深夜还在复习"),
    ("我没在准备考试", "准备考试"),
    ("梦见考试\n真慌张", "真慌张"),
])
async def test_even_a_wrong_verdict_cannot_lift_nonassertions(text, quote):
    await extract(client_for(candidates(), approved(quote, quote, quote)), text, "还在复习呢")
    assert not core._MEMORY_V2_STORE.build_state_card("111", now=NOW, query="考试")
    assert not daily_memory.recall_items("111", now=NOW)
    assert not event_memory._active_events("111", NOW)


async def test_verification_is_isolated_and_per_claim():
    seed("用户正在准备搬家", "work_move")
    text = "昨晚梦见考试。现实中我在准备面试\n中午吃了炸鸡"
    payload = candidates()
    payload["items"][0] = dict(FACT, value="用户在准备面试", key="work_interview")
    payload["daily"][0]["text"] = "中午吃了炸鸡"
    client = client_for(payload, approved("我在准备面试", "中午吃了炸鸡"))
    result = await extract(client, text + "\n[图片：私有图片描述]", "机器人自己的猜测", authored_text=text)
    assert [m["value"] for m in result] == ["用户在准备面试"]
    assert result[0]["source"]["evidence_quote"] == "我在准备面试"
    assert [e["text"] for e in daily_memory.recall_items("111", now=NOW)] == ["中午吃了炸鸡"]
    assert not event_memory._active_events("111", NOW)
    assert client.chat.completions.create.await_count == 2
    check = str(client.chat.completions.create.await_args.kwargs["messages"])
    assert all(t not in check for t in ["私有图片描述", "机器人自己的猜测", "用户正在准备搬家"])


@pytest.mark.parametrize("verdict", [TimeoutError(), {}, {"supported": True},
                                     {"supported": [{"index": False, "quote": "准备考试"}]}])
async def test_unverified_candidates_never_become_facts(verdict):
    assert not await extract(client_for({"items": [FACT]}, verdict), "我在准备考试")


async def test_local_correction_suppresses_immediately_and_survives_outage():
    seed()
    seed("去年参加过考试", "past_event_school", "past")
    store = core._MEMORY_V2_STORE
    assert "准备考试" not in store.build_state_card("111", now=NOW, authored_text=DENIAL)
    await extract(client_for(TimeoutError()), DENIAL)
    card = store.build_state_card("111", now=NOW, query="考试")
    assert "准备考试" not in card and "去年参加过考试" in card
    assert not any(r["text"] == FACT["value"] for r in store.history_references("111", "考试", now=NOW))


async def test_question_only_pauses_the_matching_fact():
    seed()
    seed("用户明天要搬家", "work_move")
    question = "我有说过我紧张考试吗\n我怎么说的"
    store = core._MEMORY_V2_STORE
    card = store.build_state_card("111", now=NOW, query="考试和搬家", authored_text=question)
    assert "考试" not in card and "搬家" not in card
    assert "搬家" in store.build_state_card("111", now=NOW, query="搬家")
    await extract(None, question)
    assert "考试" in core._MEMORY_V2_STORE.build_state_card("111", now=NOW, query="考试")
    for render in (store.build_state_card, store.build_preference_context):
        question = "明天考试？\n谁考试\n考什么试"
        assert "考试" not in render("111", now=NOW, query=question)
        card = render("111", now=NOW, query="谁要搬家？我在复习考试")
        assert "搬家" not in card and "考试" in card
        assert "搬家" in render("111", now=NOW, query="搬家")
    assert not await extract(client_for({"items": [FACT]}, approved("考试")), "谁考试")
    assert await extract(client_for({"items": [FACT]}, approved("我在准备考试")), "我在准备考试，谁要搬家")


async def test_newer_denial_wins_even_before_first_extraction_has_written_anything():
    client = client_for()
    source = "我正在准备考试"
    batch = candidates()
    batch["daily"] = [{"text": "正在准备考试"}]
    responses = client_for(batch, approved(source, source, source)).chat.completions.create.side_effect

    async def delayed(**kwargs):
        if len(kwargs["messages"]) == 2:
            await extract(None, DENIAL)
        return next(responses)

    client.chat.completions.create.side_effect = delayed
    await extract(client, source, preference_observed_at=NOW-timedelta(minutes=1))
    assert not core._MEMORY_V2_STORE.build_state_card("111", now=NOW, query="考试")
    assert not event_memory._active_events("111", NOW)
    assert not daily_memory.recall_items("111", now=NOW)


async def test_reality_denial_is_topic_independent_and_preserves_neighbors():
    seed("用户正在准备搬家", "work_move")
    seed("用户在准备面试", "work_interview")
    await extract(None, "那是假设，实际上我根本没有搬家呀")
    card = core._MEMORY_V2_STORE.build_state_card("111", now=NOW, query="搬家与面试")
    assert "搬家" not in card and "面试" in card


@pytest.mark.parametrize("text,quote", [
    ("朋友说他下周去南京面试，我明天要搬家", "我明天要搬家"),
    ("我最近在准备搬家，昨晚梦见钥匙丢了", "我最近在准备搬家"),
    ("梦见考试，现实中我在准备搬家", "我在准备搬家"),
])
async def test_keep_real_clause_next_to_report_or_dream(text, quote):
    move = dict(FACT, key="work_move", value="用户准备搬家")
    result = await extract(client_for({"items": [move, FACT]}, approved(quote)), text)
    assert [r["value"] for r in result] == ["用户准备搬家"]


async def test_clear_only_unique_current_copies_without_erasing_past_or_other_users():
    old = NOW - timedelta(minutes=5)
    daily_memory.add_events("111", ["正在准备考试", "中午吃了炸鸡"], now=old)
    event = dict(what="用户正在准备考试", status="ongoing", subject="user", source="user_told")
    event_memory.add_events("111", [event, dict(event, what="用户去年参加过考试", status="ended")],
                            source={"turn_id": "older_turn"}, now=old)
    event_memory.add_events("222", [event], now=old)
    await extract(None, DENIAL)
    assert [e["text"] for e in daily_memory.recall_items("111", now=NOW)] == ["中午吃了炸鸡"]
    assert [e["status"] for e in event_memory._active_events("111", NOW)] == ["ended"]
    assert len(event_memory._active_events("222", NOW)) == 1
    assert not any("准备考试" in e["text"] for e in event_memory.history_references("111", "考试"))
    event_memory.add_events("111", [event], now=old)
    assert len(event_memory._active_events("111", NOW)) == 1
    event_memory.add_events("111", [event], now=NOW+timedelta(days=2))
    assert len(event_memory._active_events("111", NOW+timedelta(days=3))) == 2


async def test_no_candidate_no_verifier_and_no_assistant_based_user_memory():
    client = client_for({"items": []})
    await extract(client, "刚下课")
    assert client.chat.completions.create.await_count == 1
    client = client_for(candidates())
    await extract(client, "[图片：准备考试]", "你在准备考试", authored_text="")
    assert client.chat.completions.create.await_count == 1
    assert not core._MEMORY_V2_STORE.build_state_card("111", now=NOW, query="考试")


@pytest.mark.parametrize("text", ["我没考试吗？", "同学说现实中没考试呀", "假如我没考试呢",
                                  "我今天没考试", "我没考试压力", "我没说过考试吗？"])
async def test_no_destructive_guess_for_uncertain_scope(text):
    seed()
    await extract(None, text)
    assert "准备考试" in core._MEMORY_V2_STORE.build_state_card("111", now=NOW, query="考试")


async def test_year_lookup_and_local_midnight():
    text = "明年是不是2027\n有什么问题"
    assert need_triggers.asks_calendar_year(text)
    assert not need_triggers.asks_calendar_year("明年一月八日出")
    for q in (text, "明年一月八日出", "现在是几几年"):
        note, _ = await need_triggers.prefetch(user_id="111", msg=q, store=None, user_city="", now=NOW)
        assert "今年是2026年" in note and "明年是2027年" in note
    midnight = datetime(2026, 12, 31, 16, tzinfo=timezone.utc)
    assert "2027年1月1日" in context_probe.frame_now(midnight)
    assert "去年是2026年" in context_probe.calendar_years(midnight)
    both = context_probe.perception_now(midnight - timedelta(minutes=30))
    assert "北京时间 2026年12月31日" in both and "墨尔本当地时间 2027年1月1日" in both
