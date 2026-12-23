"""验证同一近况从原始消息到档案、事件、回查的生命周期。"""
from datetime import datetime, timedelta

import pytest

from src.plugins.chatbot import (
    core, event_memory, memory_lifecycle as life, memory_recall, memory_v2, reply_evidence,
)

START = datetime(2026, 12, 31, 23, 55)
MIDNIGHT = datetime(2027, 1, 1)


def remember(text="我正在准备考试", key="work_exam_preparing", *, at=START, **fields):
    item = dict(kind="fact", key=key, value=text, explicit=True, confidence=0.98, **fields)
    source = dict(session_id="a", user_text=text, observed_at=at.isoformat())
    return core._MEMORY_V2_STORE.ingest("111", [item], source=source, now=at)[0]


@pytest.mark.parametrize("ttl,days", [("7d", 7), ("1d", 1), ("30D", 30), ("none", 14),
                                      ("0d", 14), ("未知", 14), ("999999d", 14), (None, 14)])
def test_deadline_is_exclusive_across_renderers_and_extraction(ttl, days):
    store = core._MEMORY_V2_STORE
    m = remember(valid_for=ttl)
    end = START + timedelta(days=days)
    assert m["expires_at"] == end.isoformat()
    for render in (store.build_state_card, store.build_preference_context):
        assert "考试" in render("111", query="考试", now=end - timedelta(seconds=1))
        assert "考试" not in render("111", query="考试", now=end)
    assert m["id"] not in memory_v2._extraction_summary(store, "111", now=end)
    assert store.history_references("111", "考试", now=end)[0]["status"] == "expired"


@pytest.mark.parametrize("text,end", [
    ("今晚要面试", MIDNIGHT), ("今天要搬家", MIDNIGHT),
    ("明早参加比赛", MIDNIGHT + timedelta(days=1)),
    ("后天去看展", MIDNIGHT + timedelta(days=2)),
    ("明年1月4日去看展", datetime(2027, 1, 5)),
    ("2027-02-13去看展", datetime(2027, 2, 14)),
    ("这周在军训", datetime(2027, 1, 4)),
    ("下周一返校", datetime(2027, 1, 5)),
])
def test_time_words_override_rough_duration_for_both_stores(text, end):
    fact = remember(text, "arrangement", valid_for="90d")
    event = event_memory.add_events("111", [dict(what=text, subject="user", status="planned")], now=START)[0]
    assert fact["expires_at"] == event["expires_at"] == end.isoformat()
    assert not event_memory._active_events("111", end)
    assert text not in event_memory.recent_summary("111", now=end)


def test_legacy_without_expiry_is_filtered_without_rewrite():
    store = core._MEMORY_V2_STORE
    remember()
    remember("我在云南", "location")
    remember("每天早上跑操", "habit_running")
    state = store._load()
    state["users"]["111"]["memories"][0].pop("expires_at")
    store._save(state)
    before = store.state_file.read_bytes()
    later = START + timedelta(days=120)
    card = store.build_state_card("111", query="考试和跑操", now=later)
    assert "云南" in card and "跑操" in card and "考试" not in card
    assert store.state_file.read_bytes() == before
    assert life.deadline(dict(value="正在备考", temporal_scope="current")) < later
    assert life.deadline(dict(value="今晚比赛", last_observed_at="2026-12-31T15:55:00Z")) == MIDNIGHT


def test_expiration_becomes_history_even_without_qq_link():
    store = core._MEMORY_V2_STORE
    remember("明天要参加考试")
    event_memory.add_events("111", [dict(subject="user", what="明天计划去面试",
                                        status="planned", entities=["面试"])], now=START)
    later = MIDNIGHT + timedelta(days=3)
    for topic in ("考试", "面试"):
        for query in (f"我之前说过{topic}吗？", f"你还记得上次{topic}吗？"):
            recalled = memory_recall.build_recall_context(store, "111", query, now=later)
            assert topic in recalled and "2026-12-31" in recalled and "完成未知" in recalled
            assert topic not in memory_recall.build_recall_context(store, "222", query, now=later)
        assert not store.build_state_card("111", query=topic, now=later)
    assert not event_memory._active_events("111", later)


def test_same_fact_renewed_only_by_new_evidence():
    store = core._MEMORY_V2_STORE
    m = remember(valid_for="7d")
    again = remember(valid_for="7d", at=START + timedelta(days=9))
    assert again["id"] == m["id"]
    assert "考试" in store.build_state_card("111", query="考试", now=START + timedelta(days=10))
    assert "考试" not in store.build_state_card("111", query="考试", now=START + timedelta(days=16))
    event = dict(subject="user", status="planned", what="明天去考试")
    source = {"turn_id": "first"}
    event_memory.add_events("111", [event], source=source, now=START)
    event_memory.add_events("111", [event], source=source, now=MIDNIGHT)
    assert not event_memory._active_events("111", MIDNIGHT + timedelta(days=1))


def test_pinned_vs_topic_and_resolved_text():
    store = core._MEMORY_V2_STORE
    remember()
    remember("我在云南", "location")
    remember("我喜欢钢琴", "interest_music")
    remember("不要给我发蜘蛛图片", "boundary_spider")
    remember("每天晚上散步", "habit_walk")
    for render in (store.build_state_card, store.build_preference_context):
        for greeting in ("", "早安", "今天准备吃什么", "晚安", "😊"):
            card = render("111", query="用户正在准备考试，喜欢钢琴和散步", authored_text=greeting, now=START)
            assert "云南" in card and "蜘蛛" in card
            assert "考试" not in card and "钢琴" not in card and "散步" not in card
        assert "考试" in render("111", query="考试", authored_text="那件事呢", now=START)
        assert "考试" not in render("111", query="考试", authored_text="那件事呢", now=START,
                                  recent_bot_text="考试加油")
        assert "考试" in render("111", query="考试", authored_text="考试怎么办", now=START,
                              recent_bot_text="考试加油")


def test_schedule_only_for_correct_day_and_message_time():
    store = core._MEMORY_V2_STORE
    item = dict(kind="fact", value="用户要面试", key="work_interview", evidence_quote="我明天要面试",
                explicit=True, confidence=0.95)
    source = dict(user_text="我明天要面试", session_id="old", preference_observed_at=START.isoformat())
    m = store.ingest("111", [item], source=source, now=MIDNIGHT)[0]
    assert m["expires_at"] == "2027-01-02T00:00:00"
    assert "面试" not in store.build_state_card("111", query="明天有什么安排", now=MIDNIGHT)
    assert "2027-01-01" in store.build_state_card("111", query="今天有什么安排", now=MIDNIGHT)
    assert "面试" not in store.build_state_card("111", query="早安", now=MIDNIGHT)


def test_cooldown_only_counts_delivered_messages_for_this_user(monkeypatch):
    monkeypatch.setattr(reply_evidence.chatlog, "chatlog_enabled", lambda: True)
    monkeypatch.setattr(reply_evidence.time, "time", lambda: 100000)
    assert reply_evidence.record_incoming("111", "a", "我在准备考试")
    assert reply_evidence.record_part("222", "b", 0, "你考试加油")
    assert not reply_evidence.recent_replies("111")
    assert reply_evidence.record_part("111", "a", 0, "今天跑操了没", modality="voice")
    assert reply_evidence.recent_replies("111", now=186399) == "今天跑操了没"
    recent = life.topics(reply_evidence.recent_replies("111", now=186399))
    event = dict(what="每天早上跑操")
    assert not life.allow_event(event, "后来呢", recent, history_question=False)
    assert life.allow_event(event, "今天跑操", recent, history_question=False)
    assert life.allow_event(event, "还记得吗", recent, history_question=True)
    assert not life.allow_event(event, "晚安", set(), history_question=False)
    assert not reply_evidence.recent_replies("111", now=186400)


def test_old_routines_and_aliases_never_become_current_hints():
    store = core._MEMORY_V2_STORE
    remember("每天早上跑操", "habit_running", temporal_scope="past")
    remember("灰宝", "her_nickname", temporal_scope="past")
    assert not store.build_habit_hint("111", "早", now=MIDNIGHT.replace(hour=7))
    assert "灰宝" not in store.build_state_card("111", query="晚安", now=START)
    assert "过去：每天早上跑操" in store.build_state_card("111", query="以前跑操", now=START)


def test_weather_uses_neither_past_nor_expired_locations():
    remember("广州", "city", temporal_scope="past")
    remember("上海", "location", at=datetime(2020, 1, 1), valid_for="7d")
    assert core._weather_city_for("111") == ""
    remember("北京", "location", temporal_scope="timeless")
    assert core._weather_city_for("111") == "北京"
