# -*- coding: utf-8 -*-
"""v3 frame：时间拆分、预取消息、相处方式不含事实。"""
import json
from datetime import datetime

from src.plugins.chatbot import context_probe, core, memory_v2


def test_frame_now_does_not_contain_exact_time_or_weather():
    text = context_probe.frame_now()
    assert text.startswith("【当前时间】")
    assert "℃" not in text          # 不注实况天气
    assert "农历" not in text
    # 不出现 HH:MM（精确时间走 recall）
    assert ":" not in text.split("【当前时间】")[1].split("。")[0]


def test_session_time_hint_only_on_trigger_or_new_session():
    assert context_probe.session_time_hint(user_msg="今天好累") == ""
    assert context_probe.session_time_hint(user_msg="晚安") != ""
    assert context_probe.session_time_hint(user_msg="在吗", is_new_session=True) != ""


def test_perception_now_has_time_and_lunar():
    text = context_probe.perception_now()
    assert "北京时间" in text and "农历" in text


def test_build_message_list_uses_v3_contexts():
    msgs = core.build_message_list(
        "你好", [], [],
        state_stable="【关于这个绿冻】\n称呼：纸鸢",
        state_dynamic="【当前状态】\n10月27日 周二，灰泽满现在没有在直播。",
        time_hint="【本场时段】现在是深夜。",
        prefetch_context="【预取】[{\"text\":\"名字是纸鸢\"}]",
    )
    joined = "\n".join(m["content"] for m in msgs if isinstance(m.get("content"), str))
    assert "【关于这个绿冻】" in joined
    assert "【当前状态】" in joined
    assert "【本场时段】" in joined
    assert "【预取】" in joined
    assert msgs[-1]["role"] == "user"
    assert "需要自称就用" in msgs[-2]["content"]
    # 不再出现旧的完整感知行（骨架正文里提到这个词不算）
    assert not any(m.get("content", "").startswith("【当前时间】") for m in msgs)


def test_state_card_has_stable_slots(tmp_path):
    state = {"users": {"u": {"memories": [
        {"id": "a", "kind": "fact", "key": "preferred_name", "value": "学长",
         "status": "confirmed", "temporal_scope": "timeless", "explicit": True,
         "source": {"role": "user", "excerpt": "叫我学长。"},
         "evidence_count": 1, "confidence": 0.9},
        {"id": "b", "kind": "fact", "key": "location", "value": "在广东",
         "status": "confirmed", "temporal_scope": "current", "explicit": True,
         "evidence_count": 1, "confidence": 0.9},
        {"id": "c", "kind": "interaction_preference", "key": "reply_length", "value": "long",
         "status": "confirmed", "temporal_scope": "timeless", "explicit": True,
         "evidence_count": 1, "confidence": 0.9},
        {"id": "d", "kind": "fact", "key": "interest_books", "value": "东野圭吾",
         "status": "confirmed", "temporal_scope": "timeless", "explicit": True,
         "evidence_count": 1, "confidence": 0.9},
        {"id": "e", "kind": "fact", "key": "real_name", "value": "胡洋",
         "status": "confirmed", "temporal_scope": "timeless", "explicit": True,
         "source": {"role": "user", "excerpt": "我的本名是胡洋。"},
         "evidence_count": 1, "confidence": 0.9},
        {"id": "f", "kind": "fact", "key": "online_name", "value": "千纸鸢",
         "status": "confirmed", "temporal_scope": "timeless", "explicit": True,
         "source": {"role": "user", "excerpt": "我的网名是千纸鸢。"},
         "evidence_count": 1, "confidence": 0.9},
        {"id": "g", "kind": "fact", "key": "address_terms", "value": "学长、机长",
         "status": "confirmed", "temporal_scope": "timeless", "explicit": True,
         "source": {"role": "user", "excerpt": "叫我学长或者机长。"},
         "evidence_count": 1, "confidence": 0.9},
        {"id": "h", "kind": "fact", "key": "relationship_trust_barrier", "value": "对人有戒备心，把灰泽满当倾诉对象",
         "status": "confirmed", "temporal_scope": "timeless", "explicit": True,
         "evidence_count": 1, "confidence": 0.9},
    ]}}}
    p = tmp_path / "state.json"
    p.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    store = memory_v2.ShadowMemoryStore(state_file=p)
    assert "兴趣" not in store.build_state_card("u")
    card = store.build_state_card("u", query="戒备心和东野圭吾")
    assert "本名：胡洋" in card
    assert "网名：千纸鸢" in card
    assert "称呼：学长、机长" in card
    assert "地点：在广东" in card
    assert "关系：对人有戒备心" in card
    assert "多说几句" in card
    assert "兴趣：东野圭吾" in card


def test_profile_context_can_exclude_facts(tmp_path):
    state = {"users": {"u": {"memories": [
        {"id": "a", "kind": "interaction_preference", "key": "support_style",
         "value": "comfort", "status": "confirmed", "temporal_scope": "timeless",
         "explicit": True, "evidence_count": 1, "confidence": 0.9},
        {"id": "b", "kind": "fact", "key": "preferred_name", "value": "纸鸢",
         "status": "confirmed", "temporal_scope": "timeless", "explicit": True,
         "source": {"role": "user", "excerpt": "叫我纸鸢。"},
         "evidence_count": 1, "confidence": 0.9},
    ]}}}
    p = tmp_path / "state.json"
    p.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    store = memory_v2.ShadowMemoryStore(state_file=p)

    style_only = store.build_preference_context("u", "今天好累", include_facts=False)
    assert "接住情绪" in style_only
    assert "纸鸢" not in style_only

    with_facts = store.build_preference_context("u", "今天好累", include_facts=True)
    assert "纸鸢" in with_facts

def test_state_card_includes_family_habits_and_recent(tmp_path):
    state = {"users": {"u": {"memories": [
        {"id": "1", "kind": "fact", "key": "family_sister", "value": "有个妹妹在读高中",
         "status": "confirmed", "temporal_scope": "timeless", "explicit": True,
         "last_observed_at": "2026-11-10T10:00:00"},
        {"id": "2", "kind": "fact", "key": "habit_morning_run",
         "value": "每天早上起床后都要跑操（学校要求）", "status": "confirmed",
         "temporal_scope": "timeless", "explicit": True,
         "habit": {"type": "routine", "cadence": "daily", "period": "morning",
                   "cues": ["跑操", "跑步"]},
         "last_observed_at": "2026-11-10T10:00:00"},
        {"id": "3", "kind": "fact", "key": "work", "value": "今天买的新游戏开服了",
         "status": "confirmed", "temporal_scope": "current", "explicit": True,
         "last_observed_at": "2026-11-17T10:00:00"},
        {"id": "4", "kind": "fact", "key": "work_old", "value": "今天去打扫卫生了",
         "status": "confirmed", "temporal_scope": "current", "explicit": True,
         "last_observed_at": "2026-10-01T10:00:00"},
    ]}}}
    p = tmp_path / "state.json"
    p.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    store = memory_v2.ShadowMemoryStore(state_file=p)
    query = "妹妹和跑操，游戏和打扫卫生"
    card = store.build_state_card("u", now=datetime(2026, 11, 17, 11), query=query)
    assert "家人：有个妹妹在读高中" in card
    assert "习惯：他每天早上" in card
    assert "近况：2026-11-17说的「今天买的新游戏开服了」" in card
    assert "游戏" not in store.build_state_card("u", now=datetime(2026, 11, 19, 10), query=query)
    assert "打扫卫生" not in card


def test_ritual_hint_only_on_cue(tmp_path):
    state = {"users": {"u": {"memories": [
        {"id": "r", "kind": "interaction_preference", "key": "ritual_goodnight",
         "value": "晚安/睡前/要睡：晚安+喜欢绿冻+爱绿冻+mua",
         "status": "confirmed", "temporal_scope": "timeless", "explicit": True,
         "last_observed_at": "2026-11-10T10:00:00"},
    ]}}}
    p = tmp_path / "state.json"
    p.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    store = memory_v2.ShadowMemoryStore(state_file=p)
    hint = store.build_ritual_hint("u", "我要睡了")
    assert "固定期待" in hint and "晚安" in hint
    assert store.build_ritual_hint("u", "早上好") == ""


def test_duplicate_event_merged_into_card():
    card = "关系：用户向灰泽满表白，称她是自己所爱的独一无二的人"
    events = [{"what": "用户向灰泽满表白，称她是自己所爱的独一无二的人",
               "date": "2026-11-14", "status": "ongoing"}]
    new_card, kept = memory_v2.merge_events_into_card(card, events)
    assert kept == []
    assert "2026-11-14" in new_card and "进行中" in new_card
