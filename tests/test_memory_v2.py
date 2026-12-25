import json
from itertools import permutations
from datetime import datetime, timedelta

import pytest

from src.plugins.chatbot import memory_v2
from src.plugins.chatbot.memory_v2 import (
    ShadowMemoryStore,
    build_extraction_prompt,
    extract_and_ingest,
    injection_enabled,
    parse_extraction_payload,
    shadow_enabled,
)


@pytest.fixture
def clock():
    return datetime(2026, 10, 6, 20, 0, 0)


@pytest.fixture
def store(tmp_path):
    return ShadowMemoryStore(
        state_file=tmp_path / "memory_v2_shadow.json",
        audit_file=tmp_path / "memory_v2_audit.jsonl",
        context_budget_chars=700,
    )


def _source(session_id="session-a", now=None, user="测试用户消息", reply="测试回复"):
    now = now or datetime(2026, 10, 6, 20, 0, 0)
    return {
        "session_id": session_id,
        "observed_at": now.isoformat(),
        "user_text": user,
        "assistant_text": reply,
    }


def test_explicit_fact_is_confirmed_with_bounded_provenance(store, clock):
    accepted = store.ingest(
        "u1",
        [{
            "kind": "fact",
            "key": "preferred_name",
            "value": "小明",
            "explicit": True,
            "confidence": 0.98,
        }],
        source=_source(now=clock, user="我叫小明，以后叫我小明"),
        now=clock,
    )

    assert len(accepted) == 1
    assert accepted[0]["status"] == "confirmed"
    assert accepted[0]["source"]["role"] == "user"
    assert accepted[0]["source"]["excerpt"] == "我叫小明，以后叫我小明"
    assert len(accepted[0]["source"]["excerpt"]) <= 240


def test_inferred_fact_is_rejected_instead_of_becoming_profile(store, clock):
    accepted = store.ingest(
        "u1",
        [{
            "kind": "fact",
            "key": "occupation",
            "value": "上班族",
            "explicit": False,
            "confidence": 0.8,
        }],
        source=_source(now=clock, user="刚下班，累死了"),
        now=clock,
    )

    assert accepted == []
    assert store.snapshot("u1")["memories"] == []


def test_inferred_preference_needs_three_observations_across_two_sessions(store, clock):
    item = {
        "kind": "interaction_preference",
        "key": "banter_tolerance",
        "value": "high",
        "explicit": False,
        "confidence": 0.75,
    }

    first = store.ingest("u1", [item], source=_source("session-a", clock), now=clock)[0]
    second = store.ingest(
        "u1", [item], source=_source("session-a", clock + timedelta(minutes=5)),
        now=clock + timedelta(minutes=5),
    )[0]
    third = store.ingest(
        "u1", [item], source=_source("session-b", clock + timedelta(days=1)),
        now=clock + timedelta(days=1),
    )[0]

    assert first["status"] == "candidate"
    assert second["status"] == "candidate"
    assert third["status"] == "confirmed"
    assert third["evidence_count"] == 3
    assert third["session_count"] == 2


def test_replaying_same_evidence_does_not_inflate_preference_confidence(store, clock):
    item = {
        "kind": "interaction_preference",
        "key": "banter_tolerance",
        "value": "high",
        "explicit": False,
        "confidence": 0.75,
    }
    source = _source("session-a", clock, user="用户继续和灰泽满互怼")

    first = store.ingest("u1", [item], source=source, now=clock)
    replayed = store.ingest("u1", [item], source=source, now=clock)

    assert first[0]["evidence_count"] == 1
    assert replayed == []
    memory = store.snapshot("u1")["memories"][0]
    assert memory["evidence_count"] == 1
    assert memory["status"] == "candidate"


def test_explicit_interaction_preference_confirms_immediately(store, clock):
    accepted = store.ingest(
        "u1",
        [{
            "kind": "interaction_preference",
            "key": "support_style",
            "value": "comfort",
            "explicit": True,
            "confidence": 0.95,
        }],
        source=_source(now=clock, user="我难受的时候不想听建议，先安慰我就好"),
        now=clock,
    )

    assert accepted[0]["status"] == "confirmed"


def _record_banter_preference(store, now, value, *, explicit, user, session="session-a",
                              observed_at=None, turn_id="", action="upsert"):
    return store.ingest(
        "u1", [{"kind": "interaction_preference", "key": "banter_tolerance",
                "value": value, "explicit": explicit, "confidence": 0.95, "action": action}],
        source={**_source(session, observed_at or now, user=user), "turn_id": turn_id}, now=now,
    )


@pytest.mark.parametrize("had_candidate", [True, False], ids=["old-candidate", "new-candidate"])
def test_explicit_preference_blocks_conflicting_inferred_confirmation(store, clock, had_candidate):
    if had_candidate:
        _record_banter_preference(store, clock, "high", explicit=False, user="哈哈，嘴挺毒")
    correction = clock + timedelta(minutes=1)
    _record_banter_preference(
        store, correction, "low", explicit=True, user="以后少互怼，别挤兑我",
    )
    observations = [("session-b", "你也太损了哈哈"), ("session-c", "这句话好损")]
    if not had_candidate:
        observations.append(("session-c", "又损我哈哈"))
    for index, (session, user) in enumerate(observations, start=1):
        _record_banter_preference(
            store, correction + timedelta(minutes=index), "high", explicit=False,
            user=user, session=session,
        )

    memories = store.snapshot("u1")["memories"]
    assert [memory["value"] for memory in memories if memory["status"] == "confirmed"] == ["low"]
    if had_candidate:
        assert next(memory for memory in memories if memory["value"] == "high")["status"] == "superseded"


def test_latest_explicit_preference_changes_effective_style(store, clock):
    _record_banter_preference(store, clock, "low", explicit=True, user="以后少互怼")
    later = clock + timedelta(days=1)
    _record_banter_preference(store, later, "high", explicit=True, user="以后平时可以多互怼")

    for context in (store.build_state_card("u1", now=later),
                    store.build_preference_context("u1", "聊聊天吧", now=later)):
        assert "普通闲聊可以更强地互怼" in context
        assert "减少针对用户的互怼和挤兑" not in context


def test_explicit_preference_uses_turn_order_when_extraction_finishes_out_of_order(store, clock):
    latest = clock + timedelta(minutes=1)
    _record_banter_preference(store, latest, "low", explicit=True, user="以后少互怼")
    delayed_write = latest + timedelta(seconds=5)
    _record_banter_preference(
        store, delayed_write, "high", explicit=True, user="以后平时可以多互怼",
        observed_at=clock,
    )

    context = store.build_state_card("u1", now=delayed_write)

    assert "减少针对用户的互怼和挤兑" in context
    assert "普通闲聊可以更强地互怼" not in context


def test_matching_inference_preserves_explicit_preference_history_source(store, clock):
    direction = "以后平时可以多互怼"
    _record_banter_preference(
        store, clock, "high", explicit=True, user=direction, turn_id="explicit-banter",
    )
    later = clock + timedelta(days=1)
    _record_banter_preference(
        store, later, "high", explicit=False, user="你也太损了哈哈", turn_id="inferred-banter",
    )

    [reference] = store.history_references("u1", "互怼", limit=1, now=later)

    assert (reference["turn_id"], reference["excerpt"], reference["observed_at"]) == (
        "explicit-banter", direction, clock.isoformat(),
    )
    assert reference["explicit"]


def test_explicit_preference_retraction_requires_user_direction_and_blocks_stale_writes(store, clock):
    _record_banter_preference(store, clock, "low", explicit=True, user="以后少互怼")
    later = clock + timedelta(minutes=2)
    _record_banter_preference(
        store, later, "low", explicit=False, user="哈哈，我刚才在开玩笑", action="retract",
    )
    assert "减少针对用户的互怼和挤兑" in store.build_state_card("u1", now=later)

    withdrawal = later + timedelta(minutes=1)
    _record_banter_preference(
        store, withdrawal, "low", explicit=True, user="忘掉我说以后少互怼的偏好", action="retract",
    )
    assert store.build_state_card("u1", now=withdrawal) == ""

    delayed_write = withdrawal + timedelta(minutes=1)
    _record_banter_preference(
        store, delayed_write, "low", explicit=True, user="以后还是少互怼吧",
        observed_at=clock + timedelta(minutes=1),
    )
    assert store.build_state_card("u1", now=delayed_write) == ""


def test_exact_preference_retraction_blocks_unseen_value_without_clearing_other_value(store, clock):
    withdrawal = clock + timedelta(minutes=2)
    _record_banter_preference(
        store, withdrawal, "high", explicit=True, user="忘掉我说平时可以多互怼的偏好",
        action="retract",
    )
    _record_banter_preference(
        store, withdrawal + timedelta(seconds=30), "low", explicit=True, user="以后少互怼",
        observed_at=clock + timedelta(minutes=1),
    )
    delayed_write = withdrawal + timedelta(minutes=1)
    _record_banter_preference(
        store, delayed_write, "high", explicit=True, user="平时可以多互怼",
        observed_at=clock,
    )

    context = store.build_state_card("u1", now=delayed_write)

    assert "减少针对用户的互怼和挤兑" in context
    assert "普通闲聊可以更强地互怼" not in context


@pytest.mark.parametrize("write_order", list(permutations(range(3))))
def test_withdrawing_replacement_preference_does_not_restore_replaced_value(store, clock, write_order):
    turns = [
        ("high", "平时可以多互怼", "upsert"),
        ("low", "以后少互怼", "upsert"),
        ("low", "忘掉我说以后少互怼的偏好", "retract"),
    ]
    for index, turn in enumerate(write_order, start=3):
        value, user, action = turns[turn]
        _record_banter_preference(
            store, clock + timedelta(minutes=index), value, explicit=True, user=user,
            action=action, observed_at=clock + timedelta(minutes=turn),
        )

    assert store.build_state_card("u1", now=clock + timedelta(minutes=6)) == ""


@pytest.fixture
def legacy_preference_conflict(store, clock):
    common = {"kind": "interaction_preference", "key": "banter_tolerance", "status": "confirmed"}
    older = (clock - timedelta(days=1)).isoformat()
    store.state_file.write_text(json.dumps({
        "schema_version": 2,
        "users": {"u1": {"memories": [
            {**common, "value": "high", "explicit": False, "last_observed_at": clock.isoformat(),
             "source": {"role": "user", "excerpt": "哈哈还互怼", "turn_id": "inferred-banter",
                        "observed_at": clock.isoformat()}},
            {**common, "value": "low", "explicit": True, "last_observed_at": older,
             "source": {"role": "user", "excerpt": "以后少互怼", "turn_id": "explicit-banter",
                        "observed_at": older}},
        ]}},
    }), encoding="utf-8")
    return store


@pytest.mark.parametrize("renderer", ["build_state_card", "build_preference_context"])
def test_explicit_preference_wins_when_loading_legacy_conflicts(legacy_preference_conflict, clock, renderer):
    context = getattr(legacy_preference_conflict, renderer)("u1", query="聊聊天吧", now=clock)

    assert "减少针对用户的互怼和挤兑" in context
    assert "普通闲聊可以更强地互怼" not in context


def test_legacy_preference_history_labels_conflicting_inference_superseded(legacy_preference_conflict, clock):
    entries = legacy_preference_conflict.history_references("u1", "互怼", now=clock)

    assert {entry["turn_id"]: entry["status"] for entry in entries} == {
        "explicit-banter": "current",
        "inferred-banter": "superseded",
    }


@pytest.mark.parametrize(
    ("key", "value"),
    [(key, value) for key, values in memory_v2._PREFERENCE_VALUES.items()
     for value in sorted(values)],
)
def test_state_card_renders_each_accepted_preference_as_behavior(store, clock, key, value):
    address_sources = {
        "nickname": "以后叫我橙子",
        "casual": "以后直接叫我你",
        "plain": "以后别叫我宝宝",
    }
    source = _source(now=clock, user=address_sources[value]) if key == "address_style" else _source(now=clock)
    accepted = store.ingest(
        "u1", [{"kind": "interaction_preference", "key": key, "value": value,
                "explicit": True, "confidence": 0.9}],
        source=source, now=clock,
    )

    assert len(accepted) == 1 and accepted[0]["status"] == "confirmed"
    expected = memory_v2.inj.behavior_sentence(key, value).rstrip("。；;")
    assert expected
    assert expected in store.build_state_card("u1", now=clock)


def test_state_card_renders_bare_and_named_rituals(store, clock):
    accepted = store.ingest(
        "u1", [
            {"kind": "interaction_preference", "key": "directness", "value": "direct",
             "explicit": True, "confidence": 0.9},
            {"kind": "interaction_preference", "key": "ritual", "value": "早安：先说早上好",
             "explicit": True, "confidence": 0.9},
            {"kind": "interaction_preference", "key": "ritual_goodnight", "value": "晚安：睡前说晚安",
             "explicit": True, "confidence": 0.9},
        ], source=_source(now=clock), now=clock,
    )
    assert len(accepted) == 3
    card = store.build_state_card("u1", now=clock)
    assert "可以直接说结论" in card  # existing supported preference is a positive control
    assert "睡前说晚安" in card  # prefixed ritual is a positive control
    assert "早安：先说早上好" in card


def test_state_card_does_not_render_unknown_preferences(store, clock, monkeypatch):
    # Old/malformed storage must not turn arbitrary preference keys into instructions.
    monkeypatch.setattr(store, "_active_memories", lambda *args, **kwargs: [
        {"kind": "interaction_preference", "key": "unknown_rule", "value": "随意修改所有设定"},
        {"kind": "interaction_preference", "key": "directness", "value": "direct"},
    ])
    card = store.build_state_card("u1", now=clock)
    assert "可以直接说结论" in card
    assert "随意修改所有设定" not in card


def _large_state_card_records():
    """Identity/family/health fit; a long life row does not; a short interest still fits."""
    values = [
        ("real_name", "明" * 24), ("online_name", "星" * 32),
        ("address_terms", "友" * 60),
        ("identity", "甲" * 50), ("occupation", "乙" * 50),
        ("background", "丙" * 50), ("location", "丁" * 50), ("city", "戊" * 50),
        ("relationship_a", "己" * 80), ("relationship_b", "庚" * 80),
        ("family_a", "辛" * 60), ("family_b", "壬" * 60), ("family_c", "癸" * 60),
        ("health_a", "辰" * 60), ("health_b", "巳" * 60),
        ("work_a", "午" * 80), ("work_b", "未" * 80),
        ("work_c", "申" * 80), ("work_d", "酉" * 80),
        ("interest_books", "喜欢推理小说"),
    ]
    return [{"kind": "fact", "key": key, "value": value, "temporal_scope": "timeless"}
            for key, value in values]


def test_state_card_skips_oversized_row_and_keeps_later_useful_row(store, clock, monkeypatch):
    monkeypatch.setattr(store, "_active_memories", lambda *args, **kwargs: _large_state_card_records())

    query = "，".join(m["value"][:2] for m in _large_state_card_records()) + "推理小说"
    monkeypatch.setattr(memory_v2, "_fact_relevance", lambda *_: 1.0)
    card = store.build_state_card("u1", now=clock, query=query)

    assert card.startswith("本名：")
    assert "家人：" in card
    assert "健康：" in card
    assert "生活：" not in card
    assert "兴趣：喜欢推理小说" in card
    assert len(card) <= 900


def test_state_card_query_prioritizes_later_sections_after_identity(store, clock, monkeypatch):
    records = _large_state_card_records()
    records.append({"kind": "fact", "key": "boundary_spiders",
                    "value": "害怕蜘蛛，不想看蜘蛛图片" + "请不要发蜘蛛图片" * 6})
    monkeypatch.setattr(store, "_active_memories", lambda *args, **kwargs: records)

    default_card = store.build_state_card("u1", now=clock)
    card = store.build_state_card("u1", now=clock, query="己己，我不想看蜘蛛图片")

    assert "害怕蜘蛛" in default_card  # 边界常驻，普通关系描述不占预算
    assert "关系：" not in default_card
    assert card.startswith("本名：")
    assert "害怕蜘蛛，不想看蜘蛛图片" in card
    assert card.index("地点：") < card.index("雷区：") < card.index("关系：")
    assert len(card) <= 900


def test_state_card_query_selects_relevant_item_beyond_section_limit(store, clock, monkeypatch):
    records = [
        {"kind": "fact", "key": f"interest_{index}", "value": value}
        for index, value in enumerate(["喜欢足球", "喜欢钢琴", "喜欢书法", "喜欢天文望远镜"])
    ]
    monkeypatch.setattr(store, "_active_memories", lambda *args, **kwargs: records)

    default_card = store.build_state_card("u1", now=clock)
    card = store.build_state_card("u1", now=clock, query="我的天文望远镜怎么选")

    assert "兴趣" not in default_card
    assert "喜欢足球；喜欢钢琴；喜欢书法" in store.build_state_card("u1", now=clock, query="足球钢琴书法")
    assert "天文望远镜" not in default_card
    assert "兴趣：喜欢天文望远镜" in card
    assert len(card) <= 900


def test_state_card_query_uses_preference_behavior_when_packing_attitude(store, clock, monkeypatch):
    preferences = [
        ("support_style", "comfort"), ("banter_tolerance", "low"),
        ("directness", "gentle"), ("address_style", "nickname"),
        ("reply_length", "long"), ("care_initiative", "proactive"),
    ]
    records = [{"kind": "interaction_preference", "key": key, "value": value}
               for key, value in preferences]
    monkeypatch.setattr(store, "_active_memories", lambda *args, **kwargs: records)

    card = store.build_state_card("u1", now=clock, query="希望你主动关心我一句")

    assert card.startswith("相处：察觉用户状态变化时可以主动关心一句")
    assert len(card) <= 900


def test_timebound_fact_expires_but_stable_fact_survives(store, clock):
    """时效性近况：`valid_for` 给期限，到期后不再注入；长期事实不受影响。"""
    store.ingest(
        "u1",
        [
            {"kind": "fact", "key": "exam_status", "value": "正在准备考试",
             "temporal_scope": "current", "valid_for": "3d",
             "explicit": True, "confidence": 0.9},
            {"kind": "fact", "key": "location", "value": "在曼谷",
             "temporal_scope": "timeless", "valid_for": "none",
             "explicit": True, "confidence": 0.9},
        ],
        source=_source(now=clock, user="我在曼谷，这几天在准备考试"),
        now=clock,
    )

    assert "准备考试" in store.build_context("u1", "你考试准备得怎么样了", now=clock)
    later = clock + timedelta(days=3, seconds=1)
    context = store.build_context("u1", "你考试准备得怎么样了", now=later)
    assert "准备考试" not in context        # 近况到期
    assert "曼谷" in context                # 长期事实 + always-on key 仍在


def test_past_facts_accumulate_instead_of_superseding(store, clock):
    """经历（past）累积——后来的经历不能顶掉先前的（通用 key 冲突曾真丢过数据）。"""
    store.ingest(
        "u1",
        [{"kind": "fact", "key": "past_experience", "value": "小时候被霸凌",
          "temporal_scope": "past", "explicit": True, "confidence": 0.9}],
        source=_source(now=clock), now=clock,
    )
    store.ingest(
        "u1",
        [{"kind": "fact", "key": "past_experience", "value": "高考前遭遇车祸",
          "temporal_scope": "past", "explicit": True, "confidence": 0.9}],
        source=_source(now=clock + timedelta(minutes=5)), now=clock + timedelta(minutes=5),
    )

    kept = [m["value"] for m in store.snapshot("u1")["memories"] if m["status"] != "superseded"]
    assert any("霸凌" in v for v in kept)
    assert any("车祸" in v for v in kept)


def test_current_facts_supersede_same_key(store, clock):
    """当前状态（current）是单值槽：同一 key 的新值顶掉旧的（换城市）。"""
    store.ingest(
        "u1",
        [{"kind": "fact", "key": "location", "value": "在广州",
          "temporal_scope": "current", "explicit": True, "confidence": 0.9}],
        source=_source(now=clock), now=clock,
    )
    store.ingest(
        "u1",
        [{"kind": "fact", "key": "location", "value": "搬到深圳了",
          "temporal_scope": "current", "explicit": True, "confidence": 0.9}],
        source=_source(now=clock + timedelta(minutes=5)), now=clock + timedelta(minutes=5),
    )

    kept = [m["value"] for m in store.snapshot("u1")["memories"] if m["status"] != "superseded"]
    assert kept == ["搬到深圳了"]


def test_history_references_trace_a_replaced_fact_without_reviving_it(store, clock):
    changes = [
        ("u1", "old-city", "在广州", "我住在广州"),
        ("u1", "new-city", "在深圳", "我现在住在深圳"),
        ("u2", "other-city", "在广州", "我也住在广州"),
    ]
    for index, (user_id, turn_id, value, user_text) in enumerate(changes):
        now = clock + timedelta(minutes=index)
        store.ingest(
            user_id, [{"kind": "fact", "key": "location", "value": value,
                       "explicit": True, "confidence": 0.9}],
            source={**_source(now=now, user=user_text), "turn_id": turn_id},
            now=now,
        )

    [old] = store.history_references("u1", "广州", now=clock + timedelta(minutes=3))
    assert (old["turn_id"], old["role"], old["status"]) == ("old-city", "user", "superseded")
    assert old["text"] == "在广州" and old["excerpt"] == "我住在广州"
    [current] = store.history_references("u1", "深圳", now=clock + timedelta(minutes=3))
    assert current["turn_id"] == "new-city" and current["status"] == "current"
    assert [m["turn_id"] for m in store.history_references("u1", "以前我说过住在哪里")] == [
        "new-city", "old-city",
    ]
    assert store.history_references("u1", "钢琴") == []
    assert store.history_references("u1", "") == []


def test_history_references_cover_preferences_requests_and_older_records(store, clock):
    records = [
        ("reply-style", "我更希望你回复短一点",
         {"kind": "interaction_preference", "key": "reply_length", "value": "short"}),
        ("goodnight", "以后偶尔主动给我发晚安",
         {"kind": "request", "key": "request_initiative", "value": "偶尔主动发晚安"}),
        ("", "我初中学过钢琴",
         {"kind": "fact", "key": "experience_piano", "value": "初中学过钢琴", "temporal_scope": "past"}),
        ("business-trip", "我最近在北京出差",
         {"kind": "fact", "key": "work_trip", "value": "在北京出差", "valid_for": "3d"}),
        ("real-name", "我叫阿易",
         {"kind": "fact", "key": "real_name", "value": "阿易"}),
        ("nickname", "以后叫我小易",
         {"kind": "fact", "key": "preferred_name", "value": "小易"}),
    ]
    for turn_id, user_text, item in records:
        source = {**_source(now=clock, user=user_text), "turn_id": turn_id}
        store.ingest("u1", [{**item, "explicit": True, "confidence": 0.9}], source=source, now=clock)

    [preference] = store.history_references("u1", "回复短一点", limit=1, now=clock)
    assert preference["turn_id"] == "reply-style" and preference["kind"] == "interaction_preference"
    [request] = store.history_references("u1", "主动发晚安", limit=1, now=clock)
    assert request["turn_id"] == "goodnight" and request["kind"] == "request"
    [past] = store.history_references("u1", "钢琴", now=clock)
    assert past["turn_id"] == "" and past["status"] == "past"
    [expired] = store.history_references("u1", "出差", now=clock + timedelta(days=4))
    assert expired["turn_id"] == "business-trip" and expired["status"] == "expired"
    assert store.history_references("u1", "我以前说过自己叫什么名字")[0]["turn_id"] == "real-name"
    assert store.history_references("u1", "我以前说过要你称呼我什么")[0]["turn_id"] == "nickname"


def test_single_valued_fact_supersedes_even_when_timeless(store, clock):
    """名字/地点/时区这类**天然单值**的键，模型标成 timeless 也必须顶替。

    实测（2026-10-11）：某用户存了 **3 份** `preferred_name`（都标 timeless → 走"累积"），
    于是每轮注入 3 次名字，还叠上"她每句都叫名字"的正反馈。
    """
    for i, value in enumerate(("小明", "阿明")):
        store.ingest(
            "u1",
            [{"kind": "fact", "key": "preferred_name", "value": value,
              "temporal_scope": "timeless", "explicit": True, "confidence": 0.9}],
            source=_source(now=clock + timedelta(minutes=i),
                           user="我叫小明" if i == 0 else "以后叫我阿明"),
            now=clock + timedelta(minutes=i),
        )

    kept = [m["value"] for m in store.snapshot("u1")["memories"] if m["status"] != "superseded"]
    assert kept == ["阿明"]


def test_multi_valued_timeless_fact_still_accumulates(store, clock):
    """但 `identity` / `background` 这类**会有多条**的，不能跟着单值键一起顶替（会真丢信息）。"""
    for i, value in enumerate(("是大学生", "在澳洲留学")):
        store.ingest(
            "u1",
            [{"kind": "fact", "key": "background", "value": value,
              "temporal_scope": "timeless", "explicit": True, "confidence": 0.9}],
            source=_source(now=clock + timedelta(minutes=i)), now=clock + timedelta(minutes=i),
        )

    kept = [m["value"] for m in store.snapshot("u1")["memories"] if m["status"] != "superseded"]
    assert sorted(kept) == ["在澳洲留学", "是大学生"]


def test_past_fact_is_not_rendered_as_current_core_profile(store, clock):
    store.ingest(
        "u1",
        [{
            "kind": "fact",
            "key": "city",
            "value": "以前住在广州，现在已经搬走",
            "temporal_scope": "past",
            "explicit": True,
            "confidence": 0.98,
        }],
        source=_source(now=clock, user="我以前住广州，现在已经搬走了"),
        now=clock,
    )

    memory = store.snapshot("u1")["memories"][0]
    assert memory["temporal_scope"] == "past"
    assert "广州" not in store.build_context("u1", "今天天气怎么样", now=clock)
    assert "过去事实" in store.build_context("u1", "我以前住哪里", now=clock)
    assert "广州" in store.build_context("u1", "我以前住哪里", now=clock)
    card = store.build_state_card("u1", query="我以前住哪里", now=clock)
    assert "过去：以前住在广州" in card and "地点：" not in card
    assert "广州" not in store.build_state_card("u1", query="晚安", now=clock)
    assert "(过去)" in memory_v2._extraction_summary(store, "u1", now=clock)


def test_bot_self_facts_are_rejected_and_user_facts_survive(store, clock):
    accepted = store.ingest(
        "u1",
        [
            {"kind": "fact", "key": "bot_version", "value": "V8.0",
             "explicit": True, "confidence": 0.99},
            {"kind": "fact", "key": "identity", "value": "灰泽满自己是澳洲留学生",
             "explicit": True, "confidence": 0.9},
            {"kind": "fact", "key": "preferred_name", "value": "小明",
             "explicit": True, "confidence": 0.99},
        ],
        source=_source(now=clock, user="你更新了 V8.0，我叫小明"),
        now=clock,
    )

    assert [m["key"] for m in accepted] == ["preferred_name"]


def test_generic_fact_key_is_kept_but_flagged(store, clock, tmp_path):
    """「什么都能装」的栏目名**只记不拦**（2026-10-16）。

    为什么不是直接拒：退掉 ≠ 清理干净，退掉 = **这件事压根没被记住**。
    实测那 5 条 `fact/moment` 里有一条是"用户向灰泽满求婚"——退了她以后就完全不知道有这回事。
    要的是**逼它改个具体名字**，不是**丢事**。所以先收下、打标记、写审计，跑几天看命中率。
    """
    accepted = store.ingest(
        "u1",
        [
            {"kind": "fact", "key": "moment", "value": "用户向灰泽满求婚",
             "explicit": True, "confidence": 0.9},
            {"kind": "fact", "key": "proposal", "value": "用户向灰泽满求婚",
             "explicit": True, "confidence": 0.9},
        ],
        source=_source(now=clock, user="请嫁给我"),
        now=clock,
    )
    # 两条都收下了——拦的话第一条就没了
    assert [m["key"] for m in accepted] == ["moment", "proposal"]

    rows = [json.loads(line) for line in
            (tmp_path / "memory_v2_audit.jsonl").read_text(encoding="utf-8").splitlines()]
    flagged = {r["key"]: r.get("generic_key")
               for r in rows if r.get("decision") == "accepted"}
    assert flagged["moment"] is True, "笼统栏目名要在审计里留痕，才能攒命中率"
    assert flagged.get("proposal") is None, "具体栏目名不该被标记"


def test_generic_key_set_covers_the_names_actually_observed():
    """名单要盯着**真实出现过的**名字，不是凭想象列的——`moment` 是实测攒了 5 条的那个。"""
    from src.plugins.chatbot import memory_v2
    assert "moment" in memory_v2._GENERIC_FACT_KEYS
    assert "info" in memory_v2._GENERIC_FACT_KEYS
    assert "preferred_name" not in memory_v2._GENERIC_FACT_KEYS
    assert "location" not in memory_v2._GENERIC_FACT_KEYS


def test_prompt_pins_the_direction_of_address_style():
    """`address_style` 填的是「**他希望灰泽满怎么称呼他自己**」，方向不能反。

    实测踩坑 2026-10-16：同一个句式"我想叫你宝宝"，两条记录分别被填成 `nickname` 和 `plain`
    两个相反的值——不管哪个对，至少有一个是错的。
    """
    prompt = build_extraction_prompt(
        user_text="u", assistant_text="a", current_summary="",
        session_id="s", observed_at=datetime(2026, 10, 6, 20, 0, 0))
    assert "他希望灰泽满怎么称呼他自己" in prompt
    assert "我想叫你宝宝" in prompt, "光说「方向」不够，要有一条能被认出来的反例"


def test_user_plan_cannot_be_stored_as_assistant_commitment(store, clock):
    accepted = store.ingest(
        "u1",
        [{
            "kind": "commitment",
            "key": "promise",
            "value": "周六直播",
            "actor": "user",
            "explicit": True,
            "confidence": 0.99,
        }],
        source=_source(now=clock, user="我打算周六直播", reply="那你加油"),
        now=clock,
    )

    assert accepted == []


def test_assistant_commitment_uses_assistant_provenance(store, clock):
    accepted = store.ingest(
        "u1",
        [{
            "kind": "commitment",
            "key": "promise",
            "value": "下次给用户唱一段",
            "actor": "assistant",
            "explicit": True,
            "confidence": 0.96,
        }],
        source=_source(now=clock, user="下次能唱吗", reply="行，下次给你唱一段"),
        now=clock,
    )

    assert accepted[0]["status"] == "active"
    assert accepted[0]["source"]["role"] == "assistant"
    assert accepted[0]["source"]["excerpt"] == "行，下次给你唱一段"


@pytest.mark.parametrize(("value", "hours"), [
    ("明天给用户发语音", 48),                     # 一次性措辞
    ("以后少说用户两句", 90 * 24),                 # 长期态度
    ("晚上陪用户学习", 14 * 24),                   # 默认承诺
])
def test_commitment_gets_ttl_by_wording(store, clock, value, hours):
    """2026-10-18：承诺必须有 TTL——旧数据里"明天…"会永久 active 被反复注入。"""
    accepted = store.ingest(
        "u1",
        [{"kind": "commitment", "key": "promise", "value": value,
          "actor": "assistant", "explicit": True, "confidence": 0.95}],
        source=_source(now=clock, reply=value),
        now=clock,
    )
    assert accepted[0]["expires_at"] == (clock + timedelta(hours=hours)).isoformat()


def test_expired_commitment_is_not_injected(store, clock):
    store.ingest(
        "u1",
        [{"kind": "commitment", "key": "promise", "value": "明天给用户发语音",
          "actor": "assistant", "explicit": True, "confidence": 0.95}],
        source=_source(now=clock, reply="明天给用户发语音"),
        now=clock,
    )
    assert "发语音" in store.build_commitment_context("u1", "明天能发语音吗", now=clock)
    assert store.build_commitment_context(
        "u1", "明天能发语音吗", now=clock + timedelta(days=3)) == ""


def test_same_key_commitment_supersedes_old_value(store, clock):
    """同一承诺 key 只留最新一条（旧实现会累积 3 条"明天发语音"）。"""
    for i, value in enumerate(("明天给用户发语音", "明天给用户发语音，说到做到")):
        store.ingest(
            "u1",
            [{"kind": "commitment", "key": "send_voice_tomorrow", "value": value,
              "actor": "assistant", "explicit": True, "confidence": 0.95}],
            source=_source(now=clock + timedelta(minutes=i), reply=value),
            now=clock + timedelta(minutes=i),
        )
    active = [m for m in store.snapshot("u1")["memories"]
              if m["kind"] == "commitment" and m["status"] == "active"]
    assert len(active) == 1
    assert active[0]["value"] == "明天给用户发语音，说到做到"


def _record_her_nickname(store, now, term, user, reply="在呢", response=None):
    item = {
        "kind": "fact", "key": "her_nickname", "value": term,
        "explicit": True, "confidence": 0.9,
    }
    if response is not None:
        item["nickname_response"] = response
    return store.ingest(
        "u1", [item], source=_source(now=now, user=user, reply=reply), now=now,
    )


def test_her_nicknames_coexist_and_are_recalled_independently(store, clock):
    assert _record_her_nickname(store, clock, "姐姐", "姐姐，睡了吗？")
    later = clock + timedelta(minutes=1)
    assert _record_her_nickname(store, later, "妈妈", "妈妈，晚安")

    sister = store.nickname_hint("u1", "姐姐在吗", now=later)
    mother = store.nickname_hint("u1", "妈妈，睡了吗？", now=later)
    assert "姐姐" in sister and "妈妈" not in sister
    assert "妈妈" in mother and "姐姐" not in mother
    assert "请用「姐姐」自称" not in sister

    recall = store.nickname_hint("u1", "我以前叫过你什么？", now=later)
    assert "姐姐" in recall and "妈妈" in recall
    assert store.nickname_hint("u2", "姐姐在吗", now=later) == ""


def test_her_nickname_is_not_injected_when_unrelated(store, clock):
    assert _record_her_nickname(store, clock, "姐姐", "姐姐，睡了吗？")
    assert store.nickname_hint("u1", "今天天气怎么样", now=clock) == ""
    assert "姐姐" not in store.build_preference_context("u1", "今天天气怎么样", now=clock)
    assert "姐姐" not in store.build_state_card("u1", now=clock)
    assert store.nickname_hint("u1", "我姐姐睡了", now=clock) == ""
    assert store.nickname_hint("u1", "[引用朋友说的：「早上好\n姐姐」] 这是什么", now=clock) == ""
    assert "姐姐" in store.nickname_hint("u1", "[引用朋友说的：「早上好」] 姐姐，早", now=clock)


def test_her_nickname_preserves_explicit_reply_and_scope(store, clock):
    assert _record_her_nickname(
        store, clock, "姐姐", "可以叫你姐姐吗？", reply="今天让你叫一次姐姐。",
        response={"stance": "accepted", "scope": "limited", "quote": "今天让你叫一次姐姐"},
    )
    later = clock + timedelta(minutes=1)
    assert _record_her_nickname(store, later, "妈妈", "妈妈，晚安")

    hint = store.nickname_hint("u1", "你上次答应我叫你姐姐了吗？", now=later)
    assert "今天让你叫一次姐姐" in hint
    assert "妈妈" not in hint

    assert store.nickname_hint("u1", "你上次答应了吗？", now=later) == ""
    prior = ["用户：可以叫你姐姐吗？", "灰泽满：今天让你叫一次姐姐。"]
    followup = store.nickname_hint("u1", "你上次答应了吗？", history=prior, now=later)
    assert "今天让你叫一次姐姐" in followup
    changed = later + timedelta(minutes=1)
    assert _record_her_nickname(
        store, changed, "姐姐", "姐姐，睡了吗？", reply="以后别叫我姐姐。",
        response={"stance": "declined", "scope": "standing", "quote": "以后别叫我姐姐"},
    )
    hint = store.nickname_hint("u1", "你以前答应我叫你姐姐了吗？", now=changed)
    assert "今天让你叫一次姐姐" in hint and "以后别叫我姐姐" in hint
    assert hint.index("以后别叫我姐姐") < hint.index("今天让你叫一次姐姐")


def test_her_nickname_ignores_invented_quote_and_ambiguous_denial(store, clock):
    assert _record_her_nickname(
        store, clock, "姐姐", "姐姐，睡了吗？", reply="谁是你姐姐啊。",
        response={"stance": "declined", "scope": "standing", "quote": "谁是你姐姐啊"},
    )
    later = clock + timedelta(minutes=1)
    assert _record_her_nickname(
        store, later, "姐姐", "姐姐，起了吗？", reply="在呢。",
        response={"stance": "accepted", "scope": "standing", "quote": "以后可以叫我姐姐"},
    )

    hint = store.nickname_hint("u1", "姐姐在吗", now=later)
    assert "姐姐" in hint
    assert "谁是你姐姐啊" not in hint
    assert "以后可以叫我姐姐" not in hint
    reply = "你可以叫我灰宝。你上次确实叫我姐姐。"
    later += timedelta(minutes=1)
    assert _record_her_nickname(
        store, later, "姐姐", "姐姐，嗯？", reply=reply,
        response={"stance": "accepted", "scope": "standing", "quote": reply},
    )
    assert "叫我灰宝" not in store.nickname_hint("u1", "姐姐在吗", now=later)
    later += timedelta(minutes=1)
    assert _record_her_nickname(
        store, later, "姐姐", "可以叫你姐姐吗？", reply="以后不可以叫我姐姐。",
        response={"stance": "accepted", "scope": "standing", "quote": "可以叫我姐姐"},
    )
    assert "明确同意" not in store.nickname_hint("u1", "姐姐在吗", now=later)


def test_self_reference_does_not_accept_obsolete_modes(store, clock):
    """只能记录有本人原话支持的具体自称，不能恢复旧的模式切换。"""
    for value in ("first_person", "nickname"):
        accepted = store.ingest(
            "u1",
            [{"kind": "interaction_preference", "key": "self_reference", "value": value,
              "explicit": True, "confidence": 0.9}],
            source=_source(now=clock), now=clock,
        )
        assert accepted == []


def _remember_fact(store, now, key, value, uid="u1"):
    return store.ingest(uid, [dict(kind="fact", key=key, value=value, explicit=True,
                                  confidence=0.9, temporal_scope="past")],
                        source=_source(user=value, now=now), now=now)[0]


async def _local_turn(store, now, text, **kwargs):
    return await extract_and_ingest(client=None, model="", store=store, user_id="u1",
                                    session_id="test", user_text=text, assistant_text="好的",
                                    observed_at=now, **kwargs)


@pytest.mark.parametrize("value,denial", [
    ("用户考试没考过（没考住）", "我前面没说什么考试啊"),
    ("用户计划下个月搬家", "我从来没提过搬家"),
])
async def test_fact_denial_suppresses_then_retracts_only_one_fact(store, clock, value, denial):
    old = _remember_fact(store, clock, "past_event_one", value)
    _remember_fact(store, clock, "past_event_one", "用户去过云南")
    _remember_fact(store, clock, "past_event_one", value, uid="u2")
    later = clock + timedelta(minutes=1)
    assert value not in store.build_state_card("u1", now=later, authored_text=denial)
    await _local_turn(store, later, denial)
    card = store.build_state_card("u1", now=later, query="云南考试搬家")
    assert value not in card and "云南" in card and value in store.build_state_card("u2", now=later, query=value)
    assert store.snapshot("u1")["memories"][0]["status"] == "superseded"
    audit = json.loads(store.audit_file.read_text("utf-8").splitlines()[-1])
    assert audit["decision"] == "retracted" and audit["memory_id"] == old["id"]


def test_fact_retract_resolves_original_with_annotation(store, clock):
    _remember_fact(store, clock, "work_exam_failed", "用户考试没考过（没考住）")
    item = dict(kind="fact", key="work_exam_failed", value="用户考试没考过",
                action="retract", explicit=True, confidence=1.0)
    store.ingest("u1", [item], source=_source(user="你记错了，我没说过考试没考过"), now=clock)
    assert not store.build_state_card("u1", now=clock, query="考试")


async def test_fact_denial_cannot_guess_or_cross_speakers(store, clock):
    _remember_fact(store, clock, "past_event_1", "用户参加绘画考试")
    for text in ("我没说过考试吗？", "他说我没提过考试", "[引用好友：「我没说过考试」] 怎么回事"):
        await _local_turn(store, clock, text)
    await _local_turn(store, clock, "我没说过考试", authored_text="晚安")
    _remember_fact(store, clock, "past_event_2", "用户报名英语考试")
    await _local_turn(store, clock, "我没说过考试")
    assert store.build_state_card("u1", now=clock, query="考试").count("考试") == 2


def test_retraction_by_id_preserves_neighbor_and_blocks_old_writes(store, clock):
    original = _remember_fact(store, clock, "past_trip", "去过云南")
    other = _remember_fact(store, clock, "past_trip", "去过福建")
    assert original["id"] in memory_v2._extraction_summary(store, "u1", "云南")
    req = dict(kind="fact", key="past_trip", value="没去云南", target_id=original["id"],
               action="retract", explicit=True, confidence=1)
    later = clock + timedelta(minutes=1)
    source = _source(user="你记错了，我根本没去云南", now=later)
    for bad in (dict(req, target_id="unknown"), dict(req, key="another_key")):
        store.ingest("u1", [bad], source=source, now=later)
    for text in ("[引用别人说的：「我没去云南」] 早", "我没去云南吗？", "他没去云南", "我没去海南"):
        store.ingest("u1", [req], source=_source(user=text, now=later), now=later)
    assert "云南" in store.build_state_card("u1", now=later, query="云南")
    store.ingest("u1", [req], source=source, now=later)
    stale = dict(_source(user="去过云南", now=later), preference_observed_at=clock.isoformat())
    assert not store.ingest("u1", [original], source=stale, now=later)
    assert store._active_memories("u1", now=later) == [other]
    _remember_fact(store, later + timedelta(minutes=5), "past_trip", "去过云南")
    assert "云南" in store.build_state_card("u1", now=later + timedelta(minutes=6), query="云南")


async def test_model_outage_does_not_lose_correction_or_change_of_name(store, clock):
    from unittest.mock import AsyncMock
    client = AsyncMock()
    client.chat.completions.create.side_effect = TimeoutError
    _remember_fact(store, clock, "work_change", "用户准备换工作")
    for text in ("我前面没说什么换工作啊", "你以后自称小满吧"):
        await extract_and_ingest(client=client, model="test", store=store, user_id="u1",
                                session_id="offline", user_text=text, assistant_text="好",
                                observed_at=clock + timedelta(seconds=1))
    assert "换工作" not in store.build_state_card("u1", now=clock)
    assert store.self_reference_for("u1", now=clock) == "小满"


async def test_standing_self_reference_is_private_replaceable_and_revocable(store, clock):
    assert store.self_reference_for("u1", "以后用灰宝来称呼自己吧", now=clock) == "灰宝"
    assert store.self_reference_for("u1", now=clock) == ""
    await _local_turn(store, clock, "[引用灰泽满自己说的：「随你叫」] 我是说让你喊自己小满")
    later = clock + timedelta(days=5)
    assert "小满" in store.build_state_card("u1", now=later, query="晚饭吃什么")
    assert store.self_reference_for("u1", now=later) == "小满"
    assert store.self_reference_for("u1", "以后你自称灰灰", now=later) == "灰灰"
    assert store.self_reference_for("u1", "以后别再自称小满了", now=later) == ""
    assert store.self_reference_for("u2", now=later) == ""
    await _local_turn(store, later, "以后你就自称灰灰吧")
    await _local_turn(store, later + timedelta(minutes=1), "你以后自称小满吧",
                      preference_observed_at=clock + timedelta(seconds=1))
    assert store.self_reference_for("u1", now=later) == "灰灰"
    await _local_turn(store, later + timedelta(minutes=2), "以后不要再自称灰灰了")
    assert store.self_reference_for("u1", now=later) == ""
    assert "灰灰" not in store.build_state_card("u1", now=later)


async def test_self_reference_reminder_is_not_an_address_to_her(store, clock):
    await _local_turn(store, clock, "对呀\n昨天不是说好开始自称小满的嘛\n要好好记住呦")
    assert store.self_reference_for("u1", now=clock) == "小满"
    assert not store.nickname_hint("u1", "小满早安", now=clock)


@pytest.mark.parametrize("v3", [True, False])
async def test_private_self_reference_replaces_default_at_generation(store, clock, monkeypatch, v3):
    from unittest.mock import AsyncMock
    from src.plugins.chatbot import core
    monkeypatch.setattr(core, "_MEMORY_V2_STORE", store)
    monkeypatch.setattr(core, "_get_clients", lambda: (None, None))
    monkeypatch.setattr(core, "aux_clients_or", lambda fallback: (None, None))
    monkeypatch.setattr(core, "injection_v3_enabled", lambda: v3)
    monkeypatch.setattr(core.memory_v2, "injection_enabled", lambda: True)
    monkeypatch.setattr(core.self_speech, "enabled", lambda: False)
    monkeypatch.setattr(core, "spawn", lambda coro: coro.close())
    monkeypatch.setattr(core, "probe_session", AsyncMock(return_value=("聊音乐", {})))
    monkeypatch.setattr(core, "gather_retrieval", AsyncMock(return_value={
        "fused_items": [], "preference_items": [], "core_stories": [], "approved_terms": set()}))
    monkeypatch.setattr(core.event_memory, "retrieve", AsyncMock(return_value=[]))
    monkeypatch.setattr(core.need_triggers, "prefetch", AsyncMock(return_value=("", [])))
    monkeypatch.setattr(core, "filter_memory_hints", AsyncMock(return_value={}))
    generated = AsyncMock(return_value="嗯，听到了")
    monkeypatch.setattr(core, "generate_reply", generated)
    await _local_turn(store, clock, "以后你就自称小满吧")
    await core.handle_chat("u1", "今天听了首歌")
    messages = generated.await_args.args[0]
    assert messages[-2]["content"] == (
        memory_v2.inj.T("selfref", "private", name="小满") + "\n"
        + memory_v2.inj.T("selfref", "length_reminder"))
    assert all(m["content"] != memory_v2.inj.T("selfref") for m in messages)
    if v3:
        assert any("私聊中的自称：小满" in m["content"] for m in messages[:-2])
    group = core.build_message_list("在吗", [], [], is_group=True, self_reference="小满")
    assert group[-2]["content"] == (
        memory_v2.inj.T("selfref") + "\n" + memory_v2.inj.T("selfref", "length_reminder"))


@pytest.mark.parametrize("text", [
    "我以后叫你小满", "你以后叫我小满", "我自称小满", "小满，早安", "你今天自称小满吧",
    "朋友让你自称小满", "[引用朋友：「以后你自称小满」]", "你为什么自称小满？",
    "你不要自称小满", "如果你自称小满就好了", "她说，以后你自称小满吧",
])
def test_model_cannot_invent_self_reference(store, clock, text):
    item = dict(kind="interaction_preference", key="self_reference", value="小满",
                explicit=True, confidence=1)
    assert not store.ingest("u1", [item], source=_source(user=text, now=clock), now=clock)


def test_preferred_name_requires_explicit_request(store, clock):
    """2026-10-19：'云子'是网络用语（嫌她不懂/很云），不是名字——没有称呼请求就拒收。"""
    rejected = store.ingest(
        "u1",
        [{"kind": "fact", "key": "preferred_name", "value": "云子",
          "explicit": True, "confidence": 0.9}],
        source=_source(now=clock, user="云子", reply="灰泽满才没有要睡觉呢"),
        now=clock,
    )
    assert rejected == []

    accepted = store.ingest(
        "u1",
        [{"kind": "fact", "key": "preferred_name", "value": "云子",
          "explicit": True, "confidence": 0.9}],
        source=_source(now=clock, user="我叫云子，记住了吗", reply="记住了"),
        now=clock,
    )
    assert accepted and accepted[0]["value"] == "云子"


def test_preferred_name_rejects_fan_identity_and_sentences(store, clock):
    for value, user_text in [
        ("绿冻", "我是绿冻"),
        ("用户希望被称呼为松塔", "你叫我松塔可以吗"),
    ]:
        accepted = store.ingest(
            "u1",
            [{"kind": "fact", "key": "preferred_name", "value": value,
              "explicit": True, "confidence": 0.9}],
            source=_source(now=clock, user=user_text, reply="嗯"),
            now=clock,
        )
        assert accepted == [], value


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("phone", "13800138000"),
        ("email", "someone@example.com"),
        ("exact_address", "某市某路 12 号 301 室"),
        ("medical_diagnosis", "确诊了某种疾病"),
    ],
)
def test_sensitive_facts_fail_closed(store, clock, key, value):
    accepted = store.ingest(
        "u1",
        [{
            "kind": "fact",
            "key": key,
            "value": value,
            "explicit": True,
            "confidence": 1.0,
        }],
        source=_source(now=clock),
        now=clock,
    )

    assert accepted == []


def test_sensitive_data_is_redacted_from_otherwise_valid_source(store, clock):
    accepted = store.ingest(
        "u1",
        [{
            "kind": "fact",
            "key": "preferred_name",
            "value": "小明",
            "explicit": True,
            "confidence": 0.99,
        }],
        source=_source(now=clock, user="我叫小明，手机号是13800138000"),
        now=clock,
    )

    assert accepted[0]["source"]["excerpt"] == "我叫小明，手机号是[redacted]"


def test_invalid_preference_value_is_rejected(store, clock):
    accepted = store.ingest(
        "u1",
        [{
            "kind": "interaction_preference",
            "key": "banter_tolerance",
            "value": "随便编一个值",
            "explicit": True,
            "confidence": 0.9,
        }],
        source=_source(now=clock),
        now=clock,
    )

    assert accepted == []


def test_context_turns_preferences_into_behavior_without_erasing_persona(store, clock):
    store.ingest(
        "u1",
        [
            {
                "kind": "interaction_preference",
                "key": "support_style",
                "value": "comfort",
                "explicit": True,
                "confidence": 0.95,
            },
            {
                "kind": "interaction_preference",
                "key": "banter_tolerance",
                "value": "high",
                "explicit": True,
                "confidence": 0.95,
            },
            {
                "kind": "emotional_state",
                "key": "current_emotion",
                "value": "因为考试结果很失落",
                "explicit": True,
                "confidence": 0.95,
            },
        ],
        source=_source(now=clock),
        now=clock,
    )

    context = store.build_context("u1", "陪我说说话", now=clock)

    assert "先接住情绪" in context
    assert "普通闲聊可以更强地互怼" in context
    assert "明显低落时暂停" in context
    assert "不改变灰泽满的核心性格、事实和边界" in context
    assert len(context) <= 700


def test_context_budget_is_hard_cap(store, clock):
    for index in range(20):
        store.ingest(
            "u1",
            [{
                "kind": "fact",
                "key": f"hobby_{index}",
                "value": f"长期喜欢第{index}种兴趣" + "很具体" * 20,
                "explicit": True,
                "confidence": 0.95,
            }],
            source=_source(f"session-{index}", clock + timedelta(minutes=index)),
            now=clock + timedelta(minutes=index),
        )

    context = store.build_context("u1", "最近喜欢什么", now=clock + timedelta(hours=1))

    assert len(context) <= 700


class TestPreferenceDimensions:
    """七个枚举偏好有行为句。具体自称和场景仪式由专用逻辑处理。"""

    NEW_DIMENSIONS = [
        ("address_style", "plain"),
        ("reply_length", "short"),
        ("topic_preference", "avoid"),
    ]

    def test_new_dimensions_validate_and_render_as_behavior(self, store, clock):
        accepted = store.ingest(
            "u1",
            [
                {"kind": "interaction_preference", "key": key, "value": value,
                 "explicit": True, "confidence": 0.9}
                for key, value in self.NEW_DIMENSIONS
            ],
            source=_source(now=clock, user="以后别叫我宝宝，回复短一点，别再聊这个话题"),
            now=clock,
        )

        assert len(accepted) == 3
        assert all(item["status"] == "confirmed" for item in accepted)

        context = store.build_preference_context("u1", "在吗", now=clock)
        assert "别用亲昵称谓" in context
        assert "回复尽量短" in context
        assert "被带到就自然岔开" in context
        assert "自称时用用户给她的昵称" not in context

    def test_unknown_value_is_rejected_for_new_dimensions(self, store, clock):
        accepted = store.ingest(
            "u1",
            [{"kind": "interaction_preference", "key": "reply_length", "value": "epic",
              "explicit": True, "confidence": 0.9}],
            source=_source(now=clock),
            now=clock,
        )

        assert accepted == []

    def test_all_dimension_values_have_behavior_sentences(self):
        from src.plugins.chatbot import injection, memory_v2

        assert len(memory_v2._PREFERENCE_VALUES) == 7
        for key, values in memory_v2._PREFERENCE_VALUES.items():
            for value in values:
                behavior = injection.behavior_sentence(key, value)
                assert behavior, f"缺少行为句：{key}={value}"


class TestRitualPreference:
    """固定仪式（2026-10-23）：晚安仪式这类长期要求，只在触发场景出现时注入。"""

    def _ingest(self, store, clock, value="晚安：晚安+喜欢你+爱绿冻+mua"):
        return store.ingest(
            "u1",
            [{"kind": "interaction_preference", "key": "ritual_goodnight", "value": value,
              "explicit": True, "confidence": 0.95}],
            source=_source(now=clock), now=clock,
        )

    def test_ritual_validates(self, store, clock):
        accepted = self._ingest(store, clock)
        assert len(accepted) == 1
        assert accepted[0]["key"] == "ritual_goodnight"

    def test_ritual_without_cue_is_rejected(self, store, clock):
        # 没有「场景：内容」就无法按场景触发，直接拒收
        assert self._ingest(store, clock, value="晚安喜欢你") == []

    def test_injected_only_at_cue(self, store, clock):
        self._ingest(store, clock)
        night = store.build_preference_context("u1", "晚安哦", now=clock)
        assert "【他的固定期待】" in night and "喜欢你" in night
        day = store.build_preference_context("u1", "今天中午吃什么", now=clock)
        assert "【他的固定期待】" not in day

    def test_used_ids_only_when_injected(self, store, clock):
        self._ingest(store, clock)
        night_ids, day_ids = [], []
        store.build_preference_context("u1", "晚安", now=clock, used_ids=night_ids)
        store.build_preference_context("u1", "吃了吗", now=clock, used_ids=day_ids)
        assert night_ids and not day_ids

    def test_extract_prompt_teaches_ritual(self):
        """提取提示词必须留着 ritual 规则：单次“晚安”不记，固定仪式要记。"""
        from src.plugins.chatbot import memory_v2
        prompt = memory_v2.MEMORY_V2_EXTRACT_PROMPT
        assert "ritual_goodnight" in prompt
        assert "固定仪式" in prompt
        assert "仪式感的晚安" in prompt

    def test_extract_prompt_teaches_structured_habit(self):
        """习惯要带 type/cadence/period/cues，而不是只写一句“有…习惯”。"""
        from src.plugins.chatbot import memory_v2
        prompt = memory_v2.MEMORY_V2_EXTRACT_PROMPT
        assert '"habit"' in prompt
        for field in ("cadence", "period", "cues", "routine", "interaction", "once"):
            assert field in prompt


class TestContextSegments:
    """`build_context` 拆成两段：靠前相处方式 / 中段约定（情绪已搬去会话记忆）。"""

    def _seed(self, store, clock):
        store.ingest(
            "u1",
            [
                {"kind": "interaction_preference", "key": "support_style", "value": "comfort",
                 "explicit": True, "confidence": 0.95},
                {"kind": "fact", "key": "preferred_name", "value": "小明",
                 "explicit": True, "confidence": 0.99},
                {"kind": "commitment", "key": "promise", "value": "下次给用户唱一段",
                 "actor": "assistant", "explicit": True, "confidence": 0.96},
            ],
            source=_source(now=clock, user="我叫小明", reply="行，下次给你唱一段"),
            now=clock,
        )

    def test_preference_segment_holds_behaviors_and_facts_only(self, store, clock):
        self._seed(store, clock)

        profile = store.build_preference_context("u1", "陪我说说话", now=clock)

        assert "先接住情绪" in profile
        assert "小明" in profile
        assert "未完成约定" not in profile
        assert "考试很失落" not in profile

    def test_commitment_segment_only_when_query_related(self, store, clock):
        self._seed(store, clock)

        assert "唱一段" in store.build_commitment_context("u1", "下次能唱吗，唱一段", now=clock)
        assert store.build_commitment_context("u1", "今天天气怎么样", now=clock) == ""

    def test_emotion_lives_in_session_memory_not_here(self, store, clock):
        """情绪不再是 v2 的 kind：抽到 emotional_state 一律拒收（它住在会话记忆）。"""
        accepted = store.ingest(
            "u1",
            [{"kind": "emotional_state", "key": "current_emotion", "value": "很失落",
              "explicit": True, "confidence": 0.9}],
            source=_source(now=clock),
            now=clock,
        )
        assert accepted == []

    def test_aggregate_context_includes_both_segments(self, store, clock):
        self._seed(store, clock)

        context = store.build_context("u1", "下次能唱吗，唱一段", now=clock)

        assert "先接住情绪" in context
        assert "唱一段" in context
        assert "考试很失落" not in context
        assert len(context) <= 700

    def test_used_ids_reports_only_injected_memories(self, store, clock):
        """条目级注入轨迹要的 id：**注入了才报**，没命中/没注入就不能报。"""
        self._seed(store, clock)
        known = {m["id"] for m in store.snapshot("u1")["memories"]}

        ids: list = []
        profile = store.build_preference_context("u1", "陪我说说话", now=clock, used_ids=ids)
        assert profile and ids and set(ids) <= known

        commit_ids: list = []
        assert store.build_commitment_context("u1", "下次能唱吗，唱一段", now=clock,
                                              used_ids=commit_ids)
        assert commit_ids and set(commit_ids) <= known

        miss_ids: list = []
        assert store.build_commitment_context("u1", "今天天气怎么样", now=clock,
                                              used_ids=miss_ids) == ""
        assert miss_ids == [], "没注入的不该出现在轨迹里"


class TestInjectionFlag:
    def test_injection_enabled_by_default(self, monkeypatch):
        monkeypatch.delenv("MEMORY_V2_INJECT", raising=False)
        assert injection_enabled() is True

    def test_injection_can_be_disabled(self, monkeypatch):
        monkeypatch.setenv("MEMORY_V2_INJECT", "0")
        assert injection_enabled() is False


def test_audit_log_is_jsonl_and_does_not_escape_user_partition(store, clock, tmp_path):
    store.ingest(
        "u1",
        [{
            "kind": "fact",
            "key": "preferred_name",
            "value": "小明",
            "explicit": True,
            "confidence": 0.98,
        }],
        source=_source(now=clock, user="我叫小明"),
        now=clock,
    )

    audit_path = tmp_path / "memory_v2_audit.jsonl"
    entries = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert entries[0]["user_id"] == "u1"
    assert entries[0]["decision"] == "accepted"
    assert "state_file" not in entries[0]


def test_delete_user_removes_state_but_keeps_other_users(store, clock):
    item = {
        "kind": "fact",
        "key": "preferred_name",
        "value": "小明",
        "explicit": True,
        "confidence": 0.98,
    }
    store.ingest("u1", [item], source=_source(now=clock, user="我叫小明"), now=clock)
    store.ingest("u2", [item | {"value": "小红"}], source=_source(now=clock, user="我叫小红"), now=clock)

    store.delete_user("u1", now=clock)

    assert store.snapshot("u1")["memories"] == []
    assert store.snapshot("u2")["memories"][0]["value"] == "小红"


class TestShadowExtraction:
    def test_shadow_enabled_by_default(self, monkeypatch):
        monkeypatch.delenv("MEMORY_V2_SHADOW", raising=False)
        assert shadow_enabled() is True

    def test_shadow_can_be_disabled(self, monkeypatch):
        monkeypatch.setenv("MEMORY_V2_SHADOW", "0")
        assert shadow_enabled() is False

    def test_parser_accepts_strict_json_or_json_fence(self):
        payload = '{"items":[{"kind":"fact","key":"city","value":"广州"}]}'
        assert parse_extraction_payload(payload)["items"][0]["key"] == "city"
        assert parse_extraction_payload(f"```json\n{payload}\n```")["items"][0]["value"] == "广州"

    @pytest.mark.parametrize("content", ["", "null", "[]", "{broken", '{"items":"no"}'])
    def test_parser_fails_closed(self, content):
        # ⚠️ 契约里 **`daily` 也一起回空**：它跟 items 走同一次调用（2026-10-17），
        #    解析失败时两边都不能漏出半个结果。
        assert parse_extraction_payload(content) == {"items": [], "daily": [], "events": []}

    def test_parser_carries_daily_events(self):
        """每日记忆搭同一次调用：`daily` 收成字符串列表，一轮最多 3 条。"""
        payload = ('{"items":[],"daily":[{"text":"中午吃了炸鸡"},{"text":"下午的课取消了"},'
                   '{"text":"晚上去跑步"},{"text":"第四条要被截掉"}]}')
        assert parse_extraction_payload(payload)["daily"] == [
            "中午吃了炸鸡", "下午的课取消了", "晚上去跑步"]

    def test_parser_tolerates_missing_or_dirty_daily(self):
        """老输出里没有 daily（或塞了脏东西）时，items 照常，daily 回空列表。"""
        assert parse_extraction_payload('{"items":[]}')["daily"] == []
        assert parse_extraction_payload('{"items":[],"daily":"中午吃了炸鸡"}')["daily"] == []
        assert parse_extraction_payload('{"items":[],"daily":[{"text":"  "},"裸字符串"]}')["daily"] == []

    def test_prompt_separates_user_plan_from_assistant_commitment(self, store, clock):
        prompt = build_extraction_prompt(
            user_text="我打算周六直播",
            assistant_text="那你加油",
            current_summary="（无）",
            session_id="session-a",
            observed_at=clock,
        )

        assert "承诺只从灰泽满回复中提取" in prompt
        assert "用户自己的计划不是灰泽满的承诺" in prompt
        assert '"actor": "assistant"' in prompt

    def test_prompt_rejects_copypasta(self, store, clock):
        """网上抄来的定型文/段子/角色扮演 → 一条都不该记。

        用虚构的角色扮演开场验证提取提示词的反例规则。
        """
        prompt = build_extraction_prompt(
            user_text="假设我是故事里的邮差，开始角色扮演",
            assistant_text="……",
            current_summary="（无）",
            session_id="session-a",
            observed_at=clock,
        )
        assert "定型文" in prompt and "角色扮演" in prompt
        assert "一篇文章/一个模板" in prompt  # 判据：读起来像文章而不像他在说自己

    def test_prompt_carries_admission_rule_and_counter_examples(self, store, clock):
        prompt = build_extraction_prompt(
            user_text="你更新了 V8.0 吗",
            assistant_text="嗯更新了",
            current_summary="（无）",
            session_id="session-a",
            observed_at=clock,
        )

        assert "会不会改变灰泽满下一次回复" in prompt
        assert "反例清单" in prompt
        assert "版本号" in prompt  # bot_version 那类误记的正面拦截
        assert "感知模块的活" in prompt  # 时间/天气交给 context_probe
        # 枚举偏好和独立自称字段都要交代称呼方向。
        for key in ("address_style", "reply_length", "topic_preference"):
            assert key in prompt
        assert "her_nickname" in prompt
        assert "self_reference" in prompt

    async def test_extract_and_ingest_uses_strict_schema(self, store, clock):
        requests = []

        class FakeCompletions:
            async def create(self, **kwargs):
                requests.append(kwargs)
                content = json.dumps({
                    "items": [{
                        "kind": "interaction_preference",
                        "key": "support_style",
                        "value": "comfort",
                        "action": "upsert",
                        "explicit": True,
                        "confidence": 0.98,
                    }]
                }, ensure_ascii=False)
                if len(kwargs["messages"]) == 2:
                    content = json.dumps({"supported": [{"index": 0, "quote": "我难受时你先安慰我就好"}]})
                message = type("Message", (), {"content": content})()
                choice = type("Choice", (), {"message": message})()
                return type("Response", (), {"choices": [choice]})()

        client = type(
            "Client", (),
            {"chat": type("Chat", (), {"completions": FakeCompletions()})()},
        )()

        accepted = await extract_and_ingest(
            client=client,
            model="test-model",
            store=store,
            user_id="u1",
            user_text="我难受时你先安慰我就好",
            assistant_text="知道了",
            session_id="session-a",
            observed_at=clock,
            preference_observed_at=clock - timedelta(seconds=5),
        )

        assert accepted[0]["status"] == "confirmed"
        assert accepted[0]["source"]["observed_at"] == (clock - timedelta(seconds=5)).isoformat()
        captured, check = requests
        assert captured["temperature"] == 0.1
        assert check["temperature"] == 0
        assert captured["max_tokens"] >= 400
        assert captured["extra_body"]["thinking"]["type"] == "disabled"

    async def test_extract_failure_does_not_write(self, store, clock):
        class BrokenCompletions:
            async def create(self, **kwargs):
                raise RuntimeError("upstream unavailable")

        client = type(
            "Client", (),
            {"chat": type("Chat", (), {"completions": BrokenCompletions()})()},
        )()

        accepted = await extract_and_ingest(
            client=client,
            model="test-model",
            store=store,
            user_id="u1",
            user_text="我叫小明",
            assistant_text="知道了",
            session_id="session-a",
            observed_at=clock,
        )

        assert accepted == []
        assert store.snapshot("u1")["memories"] == []


_NAME_ITEM = {"kind": "fact", "key": "preferred_name", "value": "小明",
              "explicit": True, "confidence": 0.98}


def test_empty_ingest_does_not_rewrite_existing_user(store, clock):
    """提取为空的轮次不该把全体用户的状态文件整份重写（只会改一个没人读的 updated_at）。"""
    store.ingest("u1", [_NAME_ITEM], source=_source(now=clock, user="我叫小明"), now=clock)
    before = store.state_file.read_bytes()
    later = clock + timedelta(hours=1)
    assert store.ingest("u1", [], source=_source(now=later), now=later) == []
    assert store.state_file.read_bytes() == before
    assert store.snapshot("u1")["memories"][0]["value"] == "小明"


def test_empty_ingest_still_creates_new_user(store, clock):
    """新用户第一次（哪怕没提取到东西）照旧建档——离线工具按 users 数统计，口径不变。"""
    store.ingest("u2", [], source=_source(now=clock), now=clock)
    state = json.loads(store.state_file.read_text(encoding="utf-8"))
    assert state["users"]["u2"]["memories"] == []


class TestFactRelevanceHygiene:
    """使用虚构数据验证边界行为。"""

    MORNING = {"kind": "fact", "key": "morning_running",
               "value": "每天早上要去跑早操（校园跑），学校要求的"}
    TIME_DIFF = {"kind": "fact", "key": "time_diff",
                 "value": "与灰泽满时差约3小时（用户当地21点多时）"}
    GAOKAO = {"kind": "fact", "key": "gaokao_regret", "value": "从高考完一直怪自己没考好"}

    def test_expanded_query_matches_routine_only(self):
        q = "用户说自己去跑步了"
        assert memory_v2._fact_relevance(q, self.MORNING) > 0
        assert memory_v2._fact_relevance(q, self.TIME_DIFF) == 0, "“用户”不能算相关"
        assert memory_v2._fact_relevance(q, self.GAOKAO) == 0, "“自己”不能算相关"

    def test_long_query_does_not_use_single_char_fallback(self):
        assert memory_v2._fact_relevance("用户说自己去跑步了", self.TIME_DIFF) == 0

    def test_short_query_still_uses_char_fallback(self):
        m = {"key": "morning_running", "value": "每天早上要跑步"}
        assert memory_v2._fact_relevance("早安", m) > 0

    def test_unrelated_short_query_stays_zero(self):
        assert memory_v2._fact_relevance("在吗", self.MORNING) == 0


class TestTimePeriodFacts:
    """当前时段的固定安排（2026-10-20）：和查询无关也要进 profile 块。"""

    def _seed(self, store, clock):
        store.ingest("u1", [
            {"kind": "fact", "key": "morning_running",
             "value": "每天早上要去跑早操（校园跑），学校要求的",
             "temporal_scope": "timeless", "explicit": True, "confidence": 0.95},
            {"kind": "fact", "key": "evening_study_hall",
             "value": "晚上七点要上晚自习",
             "temporal_scope": "current", "explicit": True, "confidence": 0.95},
            {"kind": "fact", "key": "old_morning_routine",
             "value": "以前每天早上要跑步",
             "temporal_scope": "past", "explicit": True, "confidence": 0.9},
        ], source=_source(now=clock), now=clock)

    def test_morning_injects_morning_routine_only(self, store, clock):
        self._seed(store, clock)
        ctx = store.build_preference_context("u1", "你忘了吗",
                                             now=clock.replace(hour=6, minute=30))
        assert "每天早上要去跑早操" in ctx
        assert "晚自习" not in ctx
        assert "以前每天早上要跑步" not in ctx, "过去事实不算当前时段"

    def test_evening_injects_study_hall(self, store, clock):
        self._seed(store, clock)
        ctx = store.build_preference_context("u1", "你忘了吗", now=clock)   # 20:00
        assert "晚自习" in ctx
        assert "跑早操" not in ctx

    def test_query_selected_fact_not_duplicated(self, store, clock):
        self._seed(store, clock)
        ctx = store.build_preference_context("u1", "跑步", now=clock.replace(hour=6, minute=30))
        assert ctx.count("每天早上要去跑早操") == 1

    def test_time_fact_id_goes_into_used_ids(self, store, clock):
        self._seed(store, clock)
        ids: list = []
        store.build_preference_context("u1", "你忘了吗",
                                       now=clock.replace(hour=6, minute=30), used_ids=ids)
        mem = next(m for m in store.snapshot("u1")["memories"]
                   if m["key"] == "morning_running")
        assert mem["id"] in ids


class TestHabitHint:
    """结构化习惯：只对拥有这条记忆的用户、在真正相关的情况下出现（2026-10-26）。

    旧版靠“消息短 + value 里有早上”猜；这套测试锁住升级后的边界：
    - 作息（routine）才可能按时段召回，互动（interaction）只按线索召回；
    - 每周/一次性计划不冒充“每天的习惯”；
    - “在吗/早上吃什么”不算打招呼；
    - 否定/取消/最近已提过 → 不再追着问。
    """

    def _seed(self, store, clock, key="habit_morning_run",
              value="每天早上起床后都要跑步/跑操（学校要求）", habit=None):
        item = {
            "kind": "fact", "key": key, "value": value,
            "action": "upsert", "temporal_scope": "timeless", "valid_for": "none",
            "explicit": True, "confidence": 1.0,
        }
        if habit is not None:
            item["habit"] = habit
        return store.ingest("u1", [item], source=_source(now=clock), now=clock)

    def test_hint_only_for_owner_and_greeting(self, store, clock):
        self._seed(store, clock)
        morning = clock.replace(hour=7)
        hint = store.build_habit_hint("u1", "早", now=morning)
        # 只念 value，不把英文 key 塞给模型；话术不再写死“今天也去吗”
        assert "他每天早上起床后都要跑步/跑操" in hint
        assert "今天还照不照常" in hint
        assert "habit_morning_run" not in hint
        assert "今天也去" not in hint
        # 别人没有这条记忆 → 不出现
        assert store.build_habit_hint("u2", "早", now=morning) == ""
        # 同一个人的午饭话题 → 不把早操塞进去
        assert store.build_habit_hint("u1", "今天中午吃什么", now=morning) == ""
        # 短消息不等于问候：以前“在吗/早上吃什么”也会触发
        assert store.build_habit_hint("u1", "在吗", now=morning) == ""
        assert store.build_habit_hint("u1", "早上吃什么", now=morning) == ""

    def test_morning_template_does_not_assume_going_out(self, store, clock):
        """话术要适用于喝咖啡/背单词，不能写死“今天也去”。"""
        self._seed(store, clock, key="habit_morning_coffee",
                   value="每天早上都要喝一杯咖啡")
        hint = store.build_habit_hint("u1", "早", now=clock.replace(hour=7))
        assert "他每天早上都要喝一杯咖啡" in hint
        assert "今天还照不照常" in hint
        assert "今天也去" not in hint

    def test_interaction_habit_not_triggered_by_time(self, store, clock):
        """表情包/撒娇是互动习惯，不该在晚安时按“夜间时段”自动翻出来。"""
        self._seed(store, clock, key="habit_expression_sticker",
                   value="用户习惯用表情包撒娇、求语音",
                   habit={"type": "interaction", "cadence": "daily",
                          "period": "night", "cues": ["表情包", "撒娇", "语音"]})
        night = clock.replace(hour=22)
        assert store.build_habit_hint("u1", "晚安", now=night) == ""
        hint = store.build_habit_hint("u1", "发个表情包", now=night)
        assert "他习惯用表情包" in hint
        assert "不是这一轮必须执行" in hint

    def test_weekly_habit_not_triggered_by_morning_greeting(self, store, clock):
        """每周三次的 3 公里不是“每天早上”，不能在每个“早”里都提。"""
        self._seed(store, clock, key="habit_run_3km_weekly",
                   value="除早上的日常跑外，每周还有三次 3 公里跑")
        morning = clock.replace(hour=7)
        assert store.build_habit_hint("u1", "早", now=morning) == ""
        hint = store.build_habit_hint("u1", "今天跑了3公里", now=morning)
        assert "3 公里" in hint

    def test_one_off_plan_is_not_a_fixed_habit(self, store, clock):
        """今晚熬夜看比赛是一次性计划，不能当成每天的习惯。"""
        self._seed(store, clock, key="habit_stay_up_late",
                   value="今晚要熬夜看比赛")
        night = clock.replace(hour=3)
        assert store.build_habit_hint("u1", "又熬夜了", now=night) == ""
        assert store.build_habit_hint("u1", "看比赛吗", now=night) == ""

    def test_negative_or_cancelled_routine_is_not_prompted(self, store, clock):
        """他说“不跑了/取消了”时，提示不能还叫他“今天也去”。"""
        self._seed(store, clock)
        morning = clock.replace(hour=7)
        assert store.build_habit_hint("u1", "今天不跑操了", now=morning) == ""
        assert store.build_habit_hint("u1", "跑操取消了", now=morning) == ""

    def test_negative_check_does_not_swallow_sleep_state(self, store, clock):
        """"还没睡"是夜间状态的线索，不是“今天不熬夜”的例外。"""
        self._seed(store, clock, key="habit_late_night",
                   value="每天深夜凌晨还没睡")
        night = clock.replace(hour=3)
        assert "每天深夜" in store.build_habit_hint("u1", "还没睡", now=night)
        assert store.build_habit_hint("u1", "今天不熬夜了", now=night) == ""

    def test_recent_bot_mention_suppresses_repeat(self, store, clock):
        """最近几轮她已经提过这条习惯 → 这轮不再重复提示。"""
        self._seed(store, clock)
        morning = clock.replace(hour=7)
        assert store.build_habit_hint(
            "u1", "早", now=morning, recent_bot_text="今天也去跑操吗？") == ""
        assert store.build_habit_hint(
            "u1", "早", now=morning, recent_bot_text="今天天气不错") != ""

    def test_habit_metadata_is_derived_and_stored(self, store, clock):
        accepted = self._seed(store, clock)
        meta = accepted[0]["habit"]
        assert meta["type"] == "routine"
        assert meta["cadence"] == "daily"
        assert meta["period"] == "morning"
        assert "跑操" in meta["cues"]
        assert "跑步" in meta["cues"]

    def test_legacy_habit_without_meta_is_derived_on_read(self):
        meta = memory_v2._habit_meta(
            {"key": "habit_late_night", "value": "每天深夜凌晨还没睡"})
        assert meta["type"] == "routine"
        assert meta["cadence"] == "daily"
        assert meta["period"] == "night"

    def test_habit_meta_accepts_chinese_aliases(self):
        meta = memory_v2.normalize_habit_metadata(
            {"type": "互动", "cadence": "每周", "period": "晚上",
             "cues": "表情包，撒娇"},
            key="habit_x", value="随便")
        assert meta["type"] == "interaction"
        assert meta["cadence"] == "weekly"
        assert meta["period"] == "evening"
        assert meta["cues"] == ["表情包", "撒娇"]

    def test_same_habit_key_new_value_supersedes_old(self, store, clock):
        self._seed(store, clock, value="每天早上跑操")
        self._seed(store, clock, value="每天早上跑操（学校要求）")
        active = store._active_memories("u1", now=clock)
        values = [m["value"] for m in active if m["key"] == "habit_morning_run"]
        assert values == ["每天早上跑操（学校要求）"]

    def test_habit_excluded_from_generic_facts(self, store, clock):
        self._seed(store, clock)
        active = store._active_memories("u1", now=clock)
        selected = store._select_facts(active, "早")
        assert all(not str(m.get("key", "")).startswith("habit_") for m in selected)

    def test_hint_reaches_user_message_tail(self, store, clock, monkeypatch):
        from src.plugins.chatbot import core

        monkeypatch.setattr(core.context_probe, "get_now_context", lambda city="": "")
        monkeypatch.setattr(core, "load_schedule", lambda: {})
        msgs = core.build_message_list(
            "早", [], [], habit_hint="【你记得的事】测试")
        assert msgs[-1]["role"] == "user"
        assert msgs[-3]["content"] == "【你记得的事】测试"
        assert "需要自称就用" in msgs[-2]["content"]


def test_address_terms_requires_explicit_request(store, clock):
    """使用虚构数据验证边界行为。"""
    rejected = store.ingest(
        "u1",
        [{"kind": "fact", "key": "address_terms", "value": "区泽满",
          "explicit": True, "confidence": 0.9}],
        source=_source(now=clock, user="我知道\n经典八点半\n区泽满"),
        now=clock,
    )
    assert rejected == []

    accepted = store.ingest(
        "u1",
        [{"kind": "fact", "key": "address_terms", "value": "学长、机长",
          "explicit": True, "confidence": 0.9}],
        source=_source(now=clock, user="以后叫我学长就行，外号可以叫机长"),
        now=clock,
    )
    assert accepted and accepted[0]["value"] == "学长、机长"


def test_her_name_variant_never_stored_as_user_name(store, clock):
    """「区泽满」是她的谐音称呼：写进任何用户名字字段都要拒收。"""
    for key in ("address_terms", "preferred_name", "real_name", "online_name"):
        accepted = store.ingest(
            "u1",
            [{"kind": "fact", "key": key, "value": "区泽满",
              "explicit": True, "confidence": 0.9}],
            source=_source(now=clock, user="以后叫我区泽满"),
            now=clock,
        )
        assert accepted == [], key

    # 反过来：用户给她起的称呼可以（her_nickname 不是用户名字字段）
    accepted = store.ingest(
        "u1",
        [{"kind": "fact", "key": "her_nickname", "value": "区泽满",
          "explicit": True, "confidence": 0.9}],
        source=_source(now=clock, user="区泽满"),
        now=clock,
    )
    assert accepted and accepted[0]["key"] == "her_nickname"


def test_canonical_name_keys_still_accept_normal_values(store, clock):
    for key, value, text in [
        ("real_name", "胡洋", "本名是胡洋"),
        ("online_name", "千纸鸢", "网名是千纸鸢"),
        ("preferred_name", "纸鸢", "以后叫我纸鸢"),
    ]:
        accepted = store.ingest(
            "u1",
            [{"kind": "fact", "key": key, "value": value,
              "explicit": True, "confidence": 0.9}],
            source=_source(now=clock, user=text),
            now=clock,
        )
        assert accepted and accepted[0]["value"] == value, key


def test_name_requested_as_a_question_is_available_in_the_stable_card(store, clock):
    actual_user_text = "那你还愿不愿意喊我小鱼哥哥"
    accepted = store.ingest("u1", [
        {"kind": "fact", "key": "preferred_name", "value": "小鱼哥哥",
         "explicit": True, "confidence": 0.95},
        {"kind": "interaction_preference", "key": "address_style", "value": "nickname",
         "explicit": True, "confidence": 0.95},
    ], source=_source(now=clock, user=actual_user_text), now=clock)

    assert [record["key"] for record in accepted] == ["preferred_name", "address_style"]
    assert "称呼：小鱼哥哥" in store.build_state_card("u1", now=clock)


def test_prompt_warns_name_direction():
    prompt = memory_v2.MEMORY_V2_EXTRACT_PROMPT
    assert "区泽满" in prompt
    assert "绝不能" in prompt


def test_name_facts_require_the_exact_alias_and_authored_owner(store, clock):
    for key, value, user in (
        ("preferred_name", "姐姐", "我可以叫你姐姐吗？"),
        ("preferred_name", "姐姐", "姐姐，早\n我叫小明"),
        ("preferred_name", "姐姐", "我朋友说：「以后叫我姐姐。」"),
        ("preferred_name", "姐姐", "如果你叫我姐姐的话，不许笑。"),
        ("preferred_name", "阿猫", "以后叫我阿狗。"),
        ("real_name", "阿梨", "她的名字叫阿梨。"),
        ("real_name", "阿梨", "以后叫我阿梨。"),
        ("online_name", "阿黎", "本名是阿黎。"),
        ("preferred_name", "小鱼", "我叫小鱼？"),
        ("real_name", "小鱼", "我的本名是小鱼？"),
        ("online_name", "小鱼", "网名是小鱼吗"),
    ):
        assert not store.ingest(
            "u1", [{"kind": "fact", "key": key, "value": value, "explicit": True, "confidence": 0.98}],
            source=_source(now=clock, user=user), now=clock,
        ), user
    assert not store.ingest(
        "u1", [{"kind": "fact", "key": "preferred_name", "value": "姐姐",
                "explicit": True, "confidence": 0.98}],
        source={**_source(now=clock, user="以后你叫我姐姐。"), "authored_text": ""}, now=clock,
    )
    assert store.ingest(
        "u1", [{"kind": "fact", "key": "preferred_name", "value": "姐姐",
                "explicit": True, "confidence": 0.98}],
        source=_source(now=clock, user="你能叫我姐姐吗？"), now=clock,
    )


def test_partner_facts_and_address_requests_require_authored_support(store, clock):
    for kind, key, value, user in (
        ("fact", "relationship_mate_name", "宝宝", "想我家宝宝了"),
        ("fact", "relationship_mate_name", "老婆", "想我老婆了"),
        ("fact", "family_partner", "有对象，昵称宝宝，属于用户自己的亲密关系（非灰泽满）", "这是我对象\n我家宝宝"),
        ("fact", "family_partner", "有对象，昵称宝宝", "我有对象。"),
        ("fact", "relationship_mate_name", "小夏", "朋友说：「我对象叫小夏。」"),
        ("request", "request_address", "他希望以后叫他姐姐", "可以叫你姐姐吗？"),
        ("request", "request_address", "他希望以后叫他姐姐", "以后叫我妹妹。"),
        ("request", "request_address", "他希望以后多叫他的名字", "朋友说：以后多叫我的名字。"),
        ("interaction_preference", "address_style", "nickname", "我想叫你宝宝。"),
    ):
        assert not store.ingest(
            "u1", [{"kind": kind, "key": key, "value": value, "explicit": True, "confidence": 0.98}],
            source=_source(now=clock, user=user), now=clock,
        ), user
    for kind, key, value, user in (
        ("fact", "relationship_mate_name", "小夏", "我对象叫小夏。"),
        ("fact", "family_partner", "有女朋友", "我有女朋友。"),
        ("request", "request_address", "他希望以后叫他姐姐", "以后叫我姐姐。"),
        ("request", "request_address", "他希望以后多叫他的名字", "以后多叫我的名字。"),
    ):
        assert store.ingest(
            "u1", [{"kind": kind, "key": key, "value": value, "explicit": True, "confidence": 0.98}],
            source=_source(now=clock, user=user), now=clock,
        ), user


def test_old_ungrounded_names_and_partner_claims_are_hidden_without_rewrite(store, clock):
    legacy = [
        ("fact", "preferred_name", "姐姐", "我可以叫你姐姐吗？", "timeless"),
        ("fact", "real_name", "阿青", "我的名字是阿青。", "timeless"),
        ("fact", "nickname", "阿花", "我以前叫阿花。", "timeless"),
        ("fact", "relationship_mate_name", "宝宝", "想我家宝宝了", "timeless"),
        ("fact", "family_partner", "有对象，昵称宝宝", "这是我对象", "timeless"),
        ("request", "request_address", "他希望以后叫他姐姐", "我想叫你姐姐。", "timeless"),
        ("fact", "family_partner", "有女朋友", "我有女朋友。", "timeless"),
    ]
    memories = [
        {"kind": kind, "key": key, "value": value, "temporal_scope": scope, "status": "confirmed",
         "explicit": True, "source": {"role": "user", "excerpt": user}}
        for kind, key, value, user, scope in legacy
    ]
    store.state_file.write_text(json.dumps({"users": {"u1": {"memories": memories}}}, ensure_ascii=False),
                                encoding="utf-8")
    original = store.state_file.read_bytes()
    card = store.build_state_card("u1", now=clock, query="女朋友、宝宝和姐姐")
    assert "阿青" in card and "有女朋友" in card
    assert "姐姐" not in card and "阿花" not in card and "宝宝" not in card
    assert not store.build_request_context("u1", now=clock)
    assert [row["value"] for row in store.usable_address_records("u1")] == ["阿青"]
    assert not store.history_references("u1", "宝宝", now=clock)
    assert store.history_references("u1", "阿花", now=clock)[0]["status"] == "past"
    assert store.state_file.read_bytes() == original


async def test_proposed_role_and_current_alias_definition_keep_owner(store, clock):
    user = "那雨纪当我ママ，灰泽满当我姐姐这样可以嘛"
    reply = "姐姐可以，这个灰泽满认"
    items = store.nickname_observations("u1", user, reply, now=clock)
    [proposal] = items
    assert proposal["value"] == "姐姐"
    assert proposal["nickname_response"] == {"stance": "accepted", "scope": "unspecified", "quote": reply}
    assert store.ingest("u1", items, source=_source(now=clock, user=user, reply=reply), now=clock)

    correction = "嗯嗯，姐姐就是我的宝宝"
    [alias] = await extract_and_ingest(
        client=None, model="test", store=store, user_id="u1",
        user_text="[引用朋友：「妹妹也是宝宝」]\n" + correction, authored_text=correction,
        assistant_text="明白了。", session_id="session-a", observed_at=clock,
    )
    assert alias["value"] == "宝宝" and "nickname_response" not in alias
    assert alias["source"]["authored_excerpt"] == correction and "引用朋友" in alias["source"]["excerpt"]
    assert "宝宝" in store.nickname_hint("u1", "宝宝，晚安", now=clock)
    assert "称呼：宝宝" not in store.build_state_card("u1", now=clock)
