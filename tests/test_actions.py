# -*- coding: utf-8 -*-
"""动作标记（[[语音]]/[[表情:类别]]）与动作回执。"""
from datetime import datetime, timedelta

import pytest

from src.plugins.chatbot import core
from src.plugins.chatbot import reply_style
from src.plugins.chatbot import session_memory as sm
from src.plugins.chatbot import stickers


class TestActionTags:
    def test_voice_tag_is_stripped(self):
        text, actions = reply_style.extract_action_tags("晚安啦 [[语音]]")
        assert text == "晚安啦"
        assert actions == {"voice": True, "sticker": ""}

    def test_sticker_tag_carries_group(self):
        text, actions = reply_style.extract_action_tags("好耶，那我不客气了 [[表情:开心]]")
        assert text == "好耶，那我不客气了"
        assert actions == {"voice": False, "sticker": "开心"}

    @pytest.mark.parametrize(("draft", "expected_text"), [
        ("收到啦[[害羞腼腆]]", "收到啦"),
        ("收到啦 [表情:喜欢心动]", "收到啦"),
    ], ids=["bare-group", "single-brackets"])
    def test_malformed_known_sticker_tags_are_removed_without_requesting_sticker(self, draft, expected_text):
        text, actions = reply_style.extract_action_tags(draft, sticker_groups={"害羞腼腆", "喜欢心动"})

        assert text == expected_text
        assert actions == {"voice": False, "sticker": ""}

    def test_known_groups_keep_valid_actions_and_literal_brackets(self):
        body = "原话是「[[害羞腼腆]]」；代码是`[表情:喜欢心动]`；[备注]和[[未知组]]照发。"
        draft = body + " [[表情:喜欢心动]]"

        text, actions = reply_style.extract_action_tags(draft, sticker_groups={"害羞腼腆", "喜欢心动"})

        assert text == body
        assert actions == {"voice": False, "sticker": "喜欢心动"}

    def test_single_bracket_sticker_anywhere_is_removed_without_sending(self):
        # 2026-11-20~27 的真实记录：句中的 [表情:类别] 以前会原样发给用户。
        text, actions = reply_style.extract_action_tags(
            "亲亲抱抱[表情:喜欢心动]，行了行了快闭眼，［表情:害羞腼腆］",
            sticker_groups={"喜欢心动", "害羞腼腆"},
        )
        assert text == "亲亲抱抱，行了行了快闭眼"
        assert actions == {"voice": False, "sticker": ""}

    def test_fullwidth_double_sticker_tag_uses_the_intended_group(self):
        text, actions = reply_style.extract_action_tags(
            "你这串骂得挺全啊［［表情:无语无奈］］",
            sticker_groups={"无语无奈"},
        )
        assert text == "你这串骂得挺全啊"
        assert actions == {"voice": False, "sticker": "无语无奈"}

    def test_unknown_single_sticker_label_stays_text(self):
        text, actions = reply_style.extract_action_tags(
            "这个[表情:不存在的组]照发", sticker_groups={"喜欢心动"},
        )
        assert text == "这个[表情:不存在的组]照发"
        assert actions == {"voice": False, "sticker": ""}

    def test_both_tags_and_trailing_comma(self):
        text, actions = reply_style.extract_action_tags("知道啦，[[表情：害羞]] [[语音]]")
        assert text == "知道啦"
        assert actions == {"voice": True, "sticker": "害羞"}

    @pytest.mark.parametrize(("draft", "expected_text", "expected_actions"), [
        ("[语音] 亲亲。", "亲亲。", {"voice": True, "sticker": ""}),
        ("［语音］亲亲。", "亲亲。", {"voice": True, "sticker": ""}),
        ("[唱歌:1]", "", {"voice": False, "sticker": "", "song": "1"}),
        ("「[语音]」是文字。", "「[语音]」是文字。", {"voice": False, "sticker": ""}),
    ], ids=["single-voice", "fullwidth-voice", "single-song", "quoted-voice"])
    def test_single_bracket_voice_and_song_tags_are_normalized(self, draft, expected_text,
                                                                expected_actions):
        # 历史行的 [语音] 和模型漏写的 [唱歌:1] 以前会原样发给用户；现在按动作执行。
        text, actions = reply_style.extract_action_tags(draft)
        assert text == expected_text
        assert actions == expected_actions

    def test_plain_text_unchanged(self):
        text, actions = reply_style.extract_action_tags("嗯，晚安")
        assert text == "嗯，晚安"
        assert actions == {"voice": False, "sticker": ""}

    def test_reply_is_a_str_with_actions(self):
        r = reply_style.Reply("好的", {"voice": True, "sticker": ""})
        assert r == "好的"
        assert r.actions["voice"] is True


class TestActionsBlock:
    def test_capability_block_is_opt_in(self):
        on = core.build_message_list("在吗", [], [], show_actions=True)
        off = core.build_message_list("在吗", [], [])
        assert any("你可以做的动作" in m["content"] for m in on)
        assert not any("你可以做的动作" in m["content"] for m in off)
    def test_sticker_cooldown_hides_sticker_capability_but_keeps_voice(self, monkeypatch):
        monkeypatch.setattr(stickers, "load_stickers", lambda: [{"group": "测试表情组甲"}])
        enabled = core.build_message_list("在吗", [], [], show_actions=True)
        cooling_down = core.build_message_list(
            "在吗", [], [], show_actions=True, show_sticker_action=False,
        )
        default_content = "\n".join(message["content"] for message in enabled)
        cooldown_content = "\n".join(message["content"] for message in cooling_down)

        assert "[[语音]]" in cooldown_content
        assert "[[表情:" not in cooldown_content
        assert "测试表情组甲" not in cooldown_content
        assert "[[表情:" in default_content
        assert "测试表情组甲" in default_content


class TestActionReceipts:
    def test_roundtrip_and_freshness(self):
        sm.add_last_action("u_actions", "sticker", "委屈")
        sm.add_last_action("u_actions", "feedback", "对方让你别发表情", ok=False)
        note = sm.actions_note("u_actions")
        assert "「委屈」表情包" in note and "别发表情" in note
        # 语音形态改由历史行的 [语音] 承载，不再进 last_actions
        assert "语音" not in note

    def test_stale_actions_are_not_injected(self):
        import json
        import os
        from pathlib import Path
        p = sm._file_for("u_actions")
        p.parent.mkdir(parents=True, exist_ok=True)
        old = (datetime.now() - timedelta(hours=2)).isoformat()
        p.write_text(json.dumps({
            "topic": "", "events": [], "last_active": datetime.now().isoformat(),
            "last_actions": [{"kind": "sticker", "detail": "旧表情", "t": old}],
        }, ensure_ascii=False), encoding="utf-8")
        assert sm.actions_note("u_actions") == ""


class TestVoicePreference:
    def test_long_term_request_sets_mode(self):
        sm.note_modality_feedback("u_voice", "以后都用语音跟我说话")
        assert sm.voice_preference_active("u_voice")
        assert "希望你用语音" in sm.voice_preference_note("u_voice")

    def test_current_turn_request_does_not_set_mode(self):
        sm.note_modality_feedback("u_voice2", "给我发条语音嘛")
        assert not sm.voice_preference_active("u_voice2")

    def test_cancel_clears_and_leaves_feedback(self):
        sm.note_modality_feedback("u_voice3", "以后都用语音")
        sm.note_modality_feedback("u_voice3", "还是打字吧")
        assert not sm.voice_preference_active("u_voice3")
        assert "别发语音" in sm.actions_note("u_voice3")

    def test_mode_expires(self):
        from datetime import datetime, timedelta
        now = datetime.now()
        sm.set_voice_preference("u_voice4", seconds=60)
        assert sm.voice_preference_active("u_voice4", now=now + timedelta(seconds=30))
        assert not sm.voice_preference_active("u_voice4", now=now + timedelta(seconds=61))

    def test_sticker_complaint_is_recorded(self):
        sm.note_modality_feedback("u_voice5", "别发表情包了")
        assert "别发表情" in sm.actions_note("u_voice5")

    def test_failure_outcomes_are_visible(self):
        sm.add_last_action("u_voice6", "sticker", "委屈", ok=False)
        note = sm.actions_note("u_voice6")
        assert "表情包发送失败" in note and "语音" not in note

    def test_voice_only_goes_to_audit_log(self):
        sm.log_action_event("u_voice7", "voice", ok=False)
        assert sm.actions_note("u_voice7") == ""
