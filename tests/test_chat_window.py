"""读秒窗口（chat_window）攒批/读图/归纳/分批发送逻辑的单元测试。"""
import asyncio
import inspect
import time
from datetime import datetime, timezone

import pytest

from src.plugins.chatbot import chat_window as cw
from src.plugins.chatbot import core
from src.plugins.chatbot import repeat_guard as guard


class TestRepeatGuard:
    async def test_fifth_cancels_pending_and_only_pauses_one_private_chat(self, monkeypatch):
        monkeypatch.setattr(cw, "_windows", {})
        for i in range(4):
            cw.enqueue("1", "1", f"引用{i} 自动回复", [], None, True,
                       authored_text="自动回复", message_id=str(i))
        win = cw._windows["1"]
        pending = win.task
        assert len(win.pending) == 4
        cw.enqueue("1", "1", "自动回复", [], None, True, message_id="4")
        await asyncio.sleep(0)
        assert pending.done() and not win.pending and not win.pending_meta
        cw.enqueue("1", "1", "还有人吗", [], None, True)
        assert "1" not in cw._windows
        cw.enqueue("2", "2", "自动回复", [], None, True)
        cw.enqueue("group", "1", "自动回复", [], None, False)
        assert set(cw._windows) == {"2", "group"}
        for w in cw._windows.values():
            w.task.cancel()

    def test_cooldown_is_fixed_and_does_not_replay(self, monkeypatch):
        now = 0
        monkeypatch.setattr(guard, "monotonic", lambda: now)
        for i in range(5):
            now += 60
            assert guard.block_incoming("1", "同一句 ", str(i)) == (i == 4)
        now += guard.PAUSE - 1
        assert guard.block_incoming("1", "同一句", "5")
        now += 1
        assert not guard.paused("1")
        assert not guard.block_incoming("1", "同一句", "6")

    def test_window_breaks_and_duplicate_events(self, monkeypatch):
        now = 0
        monkeypatch.setattr(guard, "monotonic", lambda: now)
        for text in ("其他内容", "", "其他内容"):
            for i in range(4):
                assert not guard.block_incoming("1", "你好", str(i))
            assert guard.block_incoming("1", "你好", "3")
            assert not guard.paused("1")
            assert not guard.block_incoming("1", text, "break")
        for i in range(8):
            now += guard.WINDOW
            assert not guard.block_incoming("1", "你好", str(i))

    async def test_broadcast_skips_paused_user(self):
        from unittest.mock import AsyncMock
        from src.plugins.chatbot import proactive
        for i in range(5):
            guard.block_incoming("1", "自动回复", str(i))
        bot = AsyncMock()
        assert await proactive.deliver_proactive(bot, 1, "你好") == "paused"
        stats = await proactive.broadcast_proactive(bot, [1, 2], "你好", record=False)
        assert stats == {"total": 1, "text": 1, "voice": 0, "failed": 0}
        bot.send_private_msg.assert_awaited_once()
        assert bot.send_private_msg.await_args.kwargs["user_id"] == "2"


class TestCombineText:
    def test_joins_texts_ignores_image_src(self):
        assert cw._combine_text([("在吗", []), ("天气咋样", []), ("", [("http://img", "")])]) == "在吗\n天气咋样"

    def test_empty(self):
        assert cw._combine_text([]) == ""


class TestImageNote:
    """图在用户消息里怎么呈现（2026-10-30 三档：完整描述 / 情绪短标签 / 本人标记）。"""

    def test_question_text_compacts_sticker_to_mood(self):
        note = cw._image_note("怎么评价", "[表情包]\n一只虫子在地上蠕动，表情很无奈")
        assert note == "[表情包：无奈]"
        assert "虫子" not in note          # 名词不许进用户消息——旧翻车的根子

    def test_short_name_or_greeting_keeps_full(self):
        assert cw._image_note("云子", "[表情包]\n躺在床上睡觉").startswith("[图片：")
        assert cw._image_note("晚安", "[表情包]\n睡觉").startswith("[图片：")

    def test_explicit_image_reference_keeps_full(self):
        assert cw._image_note("这个表情包是什么", "[表情包]\n一只虫子").startswith("[图片：")

    def test_empty_text_keeps_full(self):
        assert cw._image_note("", "[表情包]\n一只虫子").startswith("[图片：")

    def test_screenshot_always_full(self):
        assert cw._image_note("怎么评价", "[截图]\n小说封面").startswith("[图片：")

    def test_her_own_sticker_keeps_full(self):
        """图里是她自己就**不压缩**：那种图本来就在聊她，而且实测完整描述回来的句子更活。"""
        note = cw._image_note("今天好累啊", "[表情包·灰泽满本人]\n她比了个耶，表情得意")
        assert note.startswith("[图片：[表情包·灰泽满本人]")
        assert "灰泽满本人" in note

    def test_no_mood_word_falls_back_to_plain_tag(self):
        assert cw._image_note("怎么评价", "[表情包]\n一只虫子") == "[表情包]"


class TestSenderName:
    """群聊昵称解析。2026-10-30 线上报过 `name '_sender_name_cache' is not defined`——
    当时整段替换函数把缓存声明一起删了，而群聊用例都 monkeypatch 了这个函数，单测没抓到。"""

    def test_cache_declared(self):
        assert isinstance(cw._sender_name_cache, dict)

    async def test_returns_card_and_caches(self, monkeypatch):
        monkeypatch.setattr(cw, "_sender_name_cache", {})
        calls = []

        class _Bot:
            async def get_group_member_info(self, group_id, user_id):
                calls.append((group_id, user_id))
                return {"card": "甲", "nickname": "nick"}

        assert await cw._get_sender_name(_Bot(), "123", "456") == "甲"
        assert await cw._get_sender_name(_Bot(), "123", "456") == "甲"
        assert len(calls) == 1          # 第二次走缓存，不再打 API

    async def test_failure_falls_back_to_short_id(self, monkeypatch):
        monkeypatch.setattr(cw, "_sender_name_cache", {})

        class _Bot:
            async def get_group_member_info(self, **kw):
                raise RuntimeError("boom")

        assert await cw._get_sender_name(_Bot(), "1", "9876543210") == "绿冻3210"


class TestFlush:
    async def test_private_memory_keeps_acknowledged_prefix_when_send_fails(self, monkeypatch):
        win = cw._UserWindow("u1")
        win.pending = [("u1", "这次能答应吗", [])]
        win.pending_meta = [{"ts": 123.0, "message_id": "incoming-1", "quoted_message_id": "quoted-1"}]
        sent, recorded, extracted = [], [], []
        extraction_done = asyncio.Event()
        generation_started = None

        async def fake_handle(uid, text, **kwargs):
            nonlocal generation_started
            generation_started = datetime.now()
            assert kwargs["defer_memory"] is True
            assert kwargs["quoted_message_ids"] == ("quoted-1",)
            reply = core.Reply("今天可以。以后也一直可以。")
            reply.memory_context = {"user_text": text, "session_id": "scope-a"}
            return reply

        async def fake_summary(msgs):
            return ""

        async def fake_send(win, content):
            sent.append(content)
            if len(sent) == 2:
                raise RuntimeError("second part failed")
            return "outgoing-1"

        def fake_record(uid, turn_id, part_index, text, **kwargs):
            recorded.append((uid, turn_id, part_index, text, kwargs))
            return True

        async def fake_extract(uid, message, reply, session, **kwargs):
            assert kwargs["delivery_verified"] is True
            assert kwargs["preference_observed_at"] <= generation_started
            extracted.append((uid, message, reply, session, kwargs["source_turn_id"]))
            extraction_done.set()

        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "summarize_batch", fake_summary)
        monkeypatch.setattr(cw, "_send", fake_send)
        monkeypatch.setattr(cw, "should_voice", lambda *a, **k: False)
        monkeypatch.setattr(cw, "split_reply", lambda reply: ["今天可以", "以后也一直可以"])
        monkeypatch.setattr(cw, "split_delay", lambda part: 0)
        monkeypatch.setattr(cw, "SPLIT_REPLY_ENABLED", True)
        monkeypatch.setattr(cw.reply_evidence, "record_part", fake_record)
        monkeypatch.setattr(cw, "update_memory_v2_shadow_task", fake_extract)

        with pytest.raises(RuntimeError, match="second part failed"):
            await cw._flush(win)
        await asyncio.wait_for(extraction_done.wait(), timeout=1)

        assert sent == ["今天可以", "以后也一直可以"]
        [(uid, turn_id, part_index, text, metadata)] = recorded
        assert turn_id and (uid, part_index, text) == ("u1", 0, "今天可以")
        assert metadata["message_id"] == "outgoing-1"
        assert not metadata["incoming"]
        [received] = cw.reply_evidence.recall_turns("u1", turn_ids=[turn_id], role="user")
        assert received["incoming"] == [
            {"message_id": "incoming-1", "t": 123.0, "text": "这次能答应吗"},
        ]
        assert cw.get_user_history("u1") == ["用户：这次能答应吗", "灰泽满：今天可以"]
        assert extracted == [("u1", "这次能答应吗", "今天可以", "scope-a", turn_id)]
        assert win.pending == []

    async def test_flush_combines_and_splits(self, monkeypatch):
        win = cw._UserWindow("u1")
        win.pending = [("u1", "在吗", []), ("u1", "天气咋样", [])]
        captured = {}

        async def fake_handle(uid, text, vision_desc="", batch_summary="", is_group=False, user_transcript="", **kwargs):
            captured["text"] = text
            captured["vision"] = vision_desc
            captured["summary"] = batch_summary
            return "灰泽满今天嗓子特别不舒服……明天就想早点下播休息一下"

        async def fake_summarize(msgs):
            return "用户在问候并问天气"

        async def fake_describe(bot, url, file):
            raise AssertionError("无图消息不应调用视觉")

        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)
        monkeypatch.setattr(cw, "_describe_image_src", fake_describe)
        sent = []

        async def fake_send(win, content):
            sent.append(content)

        async def fake_send_voice(bot, target_id, is_private, reply_text):
            return False  # 本测试只验文字拆分路径：语音一律失败回退文字

        monkeypatch.setattr(cw, "_send", fake_send)
        monkeypatch.setattr(cw, "send_voice", fake_send_voice)

        await cw._flush(win)
        assert captured["text"] == "在吗\n天气咋样"
        assert captured["vision"] == ""
        assert captured["summary"] == "用户在问候并问天气"
        assert sent == ["灰泽满今天嗓子特别不舒服……", "明天就想早点下播休息一下"]  # 拆分 + 去句号

    async def test_private_batch_prefixes_each_event_once_without_changing_raw_text(self, monkeypatch):
        win = cw._UserWindow("u1")
        win.pending = [
            ("u1", "我刚下班\n给你看", []),
            ("u1", "", [("http://a", "fa"), ("http://b", "fb")]),
        ]
        win.pending_meta = [
            {"ts": datetime(2026, 11, 25, 15, 59, 58, tzinfo=timezone.utc).timestamp()},
            {"ts": datetime(2026, 11, 25, 16, 0, 2, tzinfo=timezone.utc).timestamp()},
        ]
        captured = {}

        async def fake_handle(uid, text, *, user_transcript, timed_user_transcript="", **kwargs):
            captured.update(text=text, raw=user_transcript, timed=timed_user_transcript)
            return ""

        async def fake_summarize(messages):
            captured["summary_input"] = messages
            return ""

        async def fake_describe(bot, url, file):
            return {"http://a": "一张猫", "http://b": "一张狗"}[url]

        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)
        monkeypatch.setattr(cw, "_describe_image_src", fake_describe)

        await cw._flush(win)

        assert captured["text"] == "我刚下班\n给你看"
        assert captured["raw"] == "我刚下班\n给你看\n[图片：一张猫]\n[图片：一张狗]"
        assert captured["summary_input"] == [("我刚下班\n给你看", ""), ("", "一张猫；一张狗")]
        assert captured["timed"] == (
            "[北京时间 2026年11月25日 23:59] 我刚下班\n给你看\n"
            "[北京时间 2026年11月26日 00:00] [图片：一张猫]\n[图片：一张狗]"
        )

    async def test_flush_reads_image_at_reply_time(self, monkeypatch):
        win = cw._UserWindow("u2")
        win.pending = [("u2", "", [("http://img1", "img1.image")])]
        captured = {}

        async def fake_handle(uid, text, vision_desc="", batch_summary="", is_group=False, user_transcript="", **kwargs):
            captured["text"] = text
            captured["vision"] = vision_desc
            captured["summary"] = batch_summary
            return "这碗面好香"

        async def fake_summarize(msgs):
            return ""

        async def fake_describe(bot, url, file):
            return "一碗加煎蛋的面"  # 视觉在回复前才解析

        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)
        monkeypatch.setattr(cw, "_describe_image_src", fake_describe)
        sent = []

        async def fake_send(win, content):
            sent.append(content)

        monkeypatch.setattr(cw, "_send", fake_send)

        await cw._flush(win)
        assert captured["text"] == ""
        assert captured["vision"] == "一碗加煎蛋的面"
        assert sent == ["这碗面好香"]

    async def test_flush_reads_all_images_of_one_message(self, monkeypatch):
        """同批复读图片只识别一次，原消息顺序和配文都保留。"""
        win = cw._UserWindow("u10")
        win.pending = [
            ("u10", "你看", [("http://a", "fa"), ("http://b", "fb")]),
            ("u10", "还是第一张", [("http://a", "fa")]),
        ]
        calls = []
        captured = {}

        async def fake_handle(uid, text, vision_desc="", batch_summary="", is_group=False, user_transcript="", **kwargs):
            captured["vision"] = vision_desc
            return "好"

        async def fake_summarize(msgs):
            captured["summary_msgs"] = msgs
            return ""

        async def fake_describe(bot, url, file):
            calls.append((url, file))
            return {"http://a": "一张猫", "http://b": "一张狗"}[url]

        async def fake_send(win_, content):
            pass

        async def fake_send_voice(*args, **kwargs):
            return False

        async def fake_pick(client, reply, avoid_groups=None, **kwargs):
            return None

        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)
        monkeypatch.setattr(cw, "_describe_image_src", fake_describe)
        monkeypatch.setattr(cw, "_send", fake_send)
        monkeypatch.setattr(cw, "send_voice", fake_send_voice)
        monkeypatch.setattr(cw, "pick_sticker", fake_pick)
        monkeypatch.setattr(cw, "_sticker_state", {})

        await cw._flush(win)
        assert sorted(calls) == [("http://a", "fa"), ("http://b", "fb")]
        assert captured["vision"] == "一张猫；一张狗；一张猫"
        assert captured["summary_msgs"] == [("你看", "一张猫；一张狗"), ("还是第一张", "一张猫")]

    async def test_sticker_description_compacted_when_text_has_topic(self, monkeypatch):
        """文字+表情包：描述压成情绪短标签，**名词不进当前批次**（2807992783 的翻车点）。

        2026-10-30 从"整段丢掉"改成"只留情绪词"：整段丢看不见"求评价/表达心情"，
        整段留又会被描述里的名词劫持话题。
        """
        win = cw._UserWindow("u11")
        win.pending = [("u11", "怎么评价", [("http://img", "f")])]
        captured = {}

        async def fake_handle(uid, text, vision_desc="", batch_summary="", is_group=False,
                              user_transcript="", **kwargs):
            captured.update(text=text, vision=vision_desc, transcript=user_transcript)
            return "好"

        async def fake_describe(bot, url, file):
            return "[表情包]\n一只绿色虫子在地上蠕动"

        async def fake_summarize(msgs):
            return ""

        async def fake_send(win_, content):
            pass

        async def fake_send_voice(*a, **k):
            return False

        async def fake_pick(client, reply, avoid_groups=None, **kwargs):
            return None

        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "_describe_image_src", fake_describe)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)
        monkeypatch.setattr(cw, "_send", fake_send)
        monkeypatch.setattr(cw, "send_voice", fake_send_voice)
        monkeypatch.setattr(cw, "pick_sticker", fake_pick)
        monkeypatch.setattr(cw, "_sticker_state", {})

        await cw._flush(win)
        assert captured["vision"] == "表情包"                 # 记录里也不留名词
        assert captured["transcript"] == "怎么评价\n[表情包]"  # 短标签还在，虫子不在
        assert "虫子" not in captured["transcript"]

    async def test_screenshot_description_kept(self, monkeypatch):
        """截图可能就是话题，不能因为带了文字就丢。"""
        win = cw._UserWindow("u12")
        win.pending = [("u12", "怎么评价", [("http://img", "f")])]
        captured = {}

        async def fake_handle(uid, text, vision_desc="", batch_summary="", is_group=False,
                              user_transcript="", **kwargs):
            captured.update(vision=vision_desc, transcript=user_transcript)
            return "好"

        async def fake_describe(bot, url, file):
            return "[截图]\n小说《空中杀人事件》的封面和简介"

        async def fake_summarize(msgs):
            return ""

        async def fake_send(win_, content):
            pass

        async def fake_send_voice(*a, **k):
            return False

        async def fake_pick(client, reply, avoid_groups=None, **kwargs):
            return None

        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "_describe_image_src", fake_describe)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)
        monkeypatch.setattr(cw, "_send", fake_send)
        monkeypatch.setattr(cw, "send_voice", fake_send_voice)
        monkeypatch.setattr(cw, "pick_sticker", fake_pick)
        monkeypatch.setattr(cw, "_sticker_state", {})

        await cw._flush(win)
        assert "小说《空中杀人事件》" in captured["vision"]
        assert "[图片：[截图]" in captured["transcript"]

    async def test_flush_vision_fallback_keeps_reply(self, monkeypatch):
        win = cw._UserWindow("u3")
        win.pending = [("u3", "", [("http://img1", "")])]
        captured = {}

        async def fake_handle(uid, text, vision_desc="", batch_summary="", is_group=False, user_transcript="", **kwargs):
            captured["vision"] = vision_desc
            return "嗯？没看清"

        async def fake_summarize(msgs):
            return ""

        async def fake_describe(bot, url, file):
            return ""  # 视觉失败

        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)
        monkeypatch.setattr(cw, "_describe_image_src", fake_describe)
        sent = []

        async def fake_send(win, content):
            sent.append(content)

        monkeypatch.setattr(cw, "_send", fake_send)

        await cw._flush(win)
        assert captured["vision"] == "灰泽满收到一张图片，但暂时没看清里面的内容"
        # 逗号/句末分段后可能拆成多条；这条测的是“兜底保证有回复”，按拼接内容判断
        assert "".join(sent) == "嗯？没看清"


class TestVoiceFlush:
    """_flush 语音优先：成句回复朗读语音、成功即不发文字；短敷衍/含内心戏括号只走文字。"""

    SENTENCE = "灰泽满今天直播聊得特别开心，下次有空我们再一起好好玩呀，明天也要来哦"  # 34 字成句

    async def _run_flush(self, monkeypatch, reply_text, voice_ok=True):
        win = cw._UserWindow("u4")
        win.pending = [("u4", "在吗", [])]
        voice_calls = []

        async def fake_handle(uid, text, vision_desc="", batch_summary="", is_group=False, user_transcript="", **kwargs):
            return reply_text

        async def fake_summarize(msgs):
            return ""

        async def fake_describe(bot, url, file):
            raise AssertionError("无图消息不应调用视觉")

        async def fake_send_voice(bot, target_id, is_private, reply_text_):
            voice_calls.append((target_id, is_private, reply_text_))
            return voice_ok  # 模拟合成/发送成败

        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)
        monkeypatch.setattr(cw, "_describe_image_src", fake_describe)
        monkeypatch.setattr(cw, "send_voice", fake_send_voice)

        # 语音成功之后还会试着配一张表情包（2026-10-05 新行为）→ 这里必须打桩，
        # 否则会真调 LLM 判定（网络），整个测试挂住。
        self.pick_calls = []

        async def fake_pick(client, reply, avoid_groups=None, **kwargs):
            self.pick_calls.append(reply)
            return None
        monkeypatch.setattr(cw, "pick_sticker", fake_pick)
        monkeypatch.setattr(cw, "_sticker_state", {})   # 冷却状态隔离，别跨用例串味
        sent = []

        async def fake_send(win, content):
            sent.append(content)

        monkeypatch.setattr(cw, "_send", fake_send)

        await cw._flush(win)
        return sent, voice_calls

    async def test_sentence_voice_replaces_text(self, monkeypatch):
        sent, voice_calls = await self._run_flush(monkeypatch, self.SENTENCE, voice_ok=True)
        assert voice_calls == [("u4", True, self.SENTENCE)]  # 成句 → 尝试语音
        assert sent == []  # 语音成功，不再刷文字（互斥不双发）

    async def test_voice_failure_falls_back_to_text(self, monkeypatch):
        sent, voice_calls = await self._run_flush(monkeypatch, self.SENTENCE, voice_ok=False)
        assert voice_calls == [("u4", True, self.SENTENCE)]  # 尝试过语音
        assert sent  # 失败回退文字分段，绝不影响收到回复

    async def test_short_ack_text_only(self, monkeypatch):
        sent, voice_calls = await self._run_flush(monkeypatch, "在呢")
        assert sent == ["在呢"]
        assert voice_calls == []  # 短敷衍词 <20 字 → 打字

    async def test_inner_paren_sentence_no_voice(self, monkeypatch):
        sent, voice_calls = await self._run_flush(monkeypatch, "今天直播聊得特别开心（小声）下次再一起")
        assert voice_calls == []  # 内心戏括号是文字专属表达，TTS 表达不了
        assert sent

    async def test_voice_path_also_tries_sticker(self, monkeypatch):
        """语音那条路原来直接 return，表情包永远是语音轮的盲区（用户 2026-10-05）。"""
        sent, voice_calls = await self._run_flush(monkeypatch, self.SENTENCE, voice_ok=True)
        assert voice_calls and sent == []       # 语音成功、没刷文字
        assert self.pick_calls == [self.SENTENCE]   # 但照样试着配了一张


class TestVoiceSurvivesInterrupt:
    """插话取消不该让"已经合成好的语音"卡在中间发不出去。

    实测症状：TTS 转出来了、消息没发出去，且**时有时无**。原因是 send_voice 里
    await _synthesize() 要几秒（GPU），用户在这几秒插话 → enqueue 的 win.task.cancel()
    打断在 await 上的它 → wav 已生成、没发出，且文字兜底也不会走
    （CancelledError 是 BaseException，except Exception 抓不到）。
    """

    SENTENCE = TestVoiceFlush.SENTENCE

    async def _setup(self, monkeypatch, supersede_during_handle=False):
        win = cw._UserWindow("u9")
        win.pending = [("u9", "在吗", [])]
        sent, voice_done = [], []

        async def fake_handle(uid, text, vision_desc="", batch_summary="", is_group=False, user_transcript="", **kwargs):
            if supersede_during_handle:
                win.generation += 1   # 模拟"她还在组织语言时，用户又发了一条"
            return self.SENTENCE

        async def fake_summarize(msgs):
            return ""

        started = asyncio.Event()

        async def slow_send_voice(bot, target_id, is_private, reply_text_):
            started.set()
            await asyncio.sleep(0.05)          # 模拟 TTS 合成的耗时
            voice_done.append(reply_text_)
            return True

        async def fake_send(win_, content):
            sent.append(content)

        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)
        monkeypatch.setattr(cw, "should_voice", lambda t, force=False: True)

        async def fake_pick(client, reply, avoid_groups=None, **kwargs):
            return None
        monkeypatch.setattr(cw, "pick_sticker", fake_pick)
        monkeypatch.setattr(cw, "_sticker_state", {})
        monkeypatch.setattr(cw, "send_voice", slow_send_voice)
        monkeypatch.setattr(cw, "_send", fake_send)
        return win, sent, voice_done, started

    async def test_cancel_during_synthesis_still_delivers_voice(self, monkeypatch):
        win, sent, voice_done, started = await self._setup(monkeypatch)
        allow_send, extraction_done = asyncio.Event(), asyncio.Event()
        evidence, extracted = [], []

        async def fake_handle(uid, text, **kwargs):
            reply = core.Reply("hzm（想了一下）今晚可以这样叫")
            reply.memory_context = {"user_text": text, "session_id": "scope-a"}
            return reply

        async def delayed_voice(bot, target_id, is_private, reply):
            started.set()
            await allow_send.wait()
            voice_done.append(reply)
            return True

        def fake_record(uid, turn_id, part_index, text, **kwargs):
            evidence.append((turn_id, part_index, text, kwargs["modality"]))
            return True

        async def fake_extract(uid, message, reply, scope, **kwargs):
            assert kwargs["delivery_verified"] is True
            extracted.append((reply, kwargs["source_turn_id"]))
            extraction_done.set()

        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "send_voice", delayed_voice)
        monkeypatch.setattr(cw.reply_evidence, "record_part", fake_record)
        monkeypatch.setattr(cw, "update_memory_v2_shadow_task", fake_extract)

        task = asyncio.create_task(cw._flush(win))
        await started.wait()          # 合成已开始
        task.cancel()                 # 用户此时插话
        with pytest.raises(asyncio.CancelledError):
            await task
        assert cw.get_user_history("u9") == []
        assert evidence == [] and extracted == []
        allow_send.set()
        await asyncio.wait_for(extraction_done.wait(), timeout=1)
        assert voice_done and sent == []
        [(turn_id, part_index, spoken, modality)] = evidence
        assert turn_id and (part_index, spoken, modality) == (0, "灰泽满今晚可以这样叫", "voice")
        assert extracted == [(spoken, turn_id)]
        assert cw.get_user_history("u9") == ["用户：在吗", f"灰泽满：{spoken}"]
        assert core.get_user_history_entries("u9")[-1]["modality"] == "voice"

    async def test_superseded_before_synthesis_skips_voice(self, monkeypatch):
        """起跑后已被新消息取代 → 不占 GPU 合成（合成完也送不出去）。"""
        win, sent, voice_done, started = await self._setup(
            monkeypatch, supersede_during_handle=True)
        await cw._flush(win)
        assert voice_done == [], "已被取代就不该再去合成"
        assert sent == [], "这轮回复已作废，别再把旧内容刷出去"


class TestEnqueue:
    async def test_enqueue_accumulates_and_new_task(self):
        cw._windows.clear()
        bot = object()
        cw.enqueue("u1", "u1", "a", [], bot, True)
        w = cw._windows["u1"]
        t1 = w.task
        gen1 = w.generation
        cw.enqueue("u1", "u1", "b", [], bot, True)
        assert w.pending == [("u1", "a", []), ("u1", "b", [])]   # 攒批
        assert w.task is not t1                       # 插话 → 新任务
        assert w.generation == gen1 + 1               # 代际递增
        # 清理：取消并让循环处理；不 await，避免"未启动即取消"的任务抛 CancelledError
        for t in (t1, w.task):
            t.cancel()
        await asyncio.sleep(0)
        cw._windows.clear()

    def test_enqueue_ignores_empty(self):
        cw._windows.clear()
        bot = object()
        cw.enqueue("u1", "u1", "", [], bot, True)
        assert "u1" not in cw._windows  # 空消息不入缓冲


class TestGroupTranscript:
    """群聊消息结构（2026-10-20）：每条带 [对灰泽满]/[未点名]，整批带点名情况。

    为什么要确定性标记：群里有好几个绿冻，主模型不该去猜"这句'你'是谁"——
    点名判定复用接话门的 `_addressed_to_her`（@ / 引用她 / 直呼名字）。
    """

    async def test_marks_batch_line_and_plain_record(self, monkeypatch):
        win = cw._UserWindow("g1")
        win.is_private = False
        win.pending = [("u1", "今天下雨了", []),
                       ("u2", "[有人@了灰泽满] 你怎么看", [])]
        captured = {}

        async def fake_name(bot, group_id, user_id):
            return "甲" if user_id == "u1" else "乙"

        async def fake_gate(client, hist, batch, thread_note=""):
            return True

        async def fake_handle(uid, text, **kwargs):
            captured.update(call_kwargs=dict(kwargs), text=text,
                            is_group=kwargs.get("is_group", False),
                            transcript=kwargs.get("user_transcript", ""),
                            record=kwargs.get("record_text"),
                            address_note=kwargs.get("group_address_note"),
                            thread_note=kwargs.get("group_thread_note"),
                            reply_to=kwargs.get("reply_to"))
            return "在呢"

        async def fake_summarize(msgs):
            return "甲在说天气；乙接了一句，最后问灰泽满怎么看"

        async def fake_pick(client, reply, avoid_groups=None, **kwargs):
            return None

        async def fake_send(win_, content):
            pass

        monkeypatch.setattr(cw, "_get_sender_name", fake_name)
        monkeypatch.setattr(cw, "should_reply_in_group", fake_gate)
        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)
        monkeypatch.setattr(cw, "summarize_group_batch", fake_summarize)
        monkeypatch.setattr(cw, "_get_clients", lambda: (object(), None))
        monkeypatch.setattr(cw, "pick_sticker", fake_pick)
        monkeypatch.setattr(cw, "_sticker_state", {})
        monkeypatch.setattr(cw, "_send", fake_send)
        monkeypatch.setattr(cw.group_memory, "upsert_members", lambda *a, **k: None)
        monkeypatch.setattr(cw.group_memory, "add_event", lambda *a, **k: None)

        await cw._flush(win)

        assert captured["is_group"] is True
        # 用户消息里不再有 [未点名]/[对灰泽满] 标记（模型会照抄）
        assert captured["transcript"] == ("[1] 甲：今天下雨了\n"
                                          "[2] 乙：你怎么看")
        assert "[未点名]" not in captured["transcript"]
        assert "[对灰泽满]" not in captured["transcript"]
        assert "[有人@了灰泽满]" not in captured["transcript"]
        # 点名情况改由系统元信息给出；**只给正向信息**，不再有“本批有人点名”的说明
        assert captured["address_note"] == "乙说「你怎么看」"
        # 对话线（带发言人）也交给主模型
        assert captured["thread_note"] == "甲在说天气；乙接了一句，最后问灰泽满怎么看"
        # 她这句回的是点她名的那位
        assert captured["reply_to"] == "乙"
        # 短期记忆记干净版：内部标记不进历史
        assert captured["record"] == ("甲：今天下雨了\n"
                                      "乙：你怎么看")
        # 调用方与 core.handle_chat 的签名必须对齐：**kwargs 假函数会把多传的参数吞掉，
        # 所以 2026-10-31 的 group_batch_note 版本错配（TypeError）在测试里看不出来。
        params = set(inspect.signature(core.handle_chat).parameters)
        unknown = set(captured["call_kwargs"]) - params
        assert not unknown, f"chat_window 传了 handle_chat 不认识的参数: {unknown}"

    async def test_images_are_inline_per_message(self, monkeypatch):
        win = cw._UserWindow("g2")
        win.is_private = False
        win.pending = [("u1", "看这个", [("http://x", "fx")])]
        captured = {}

        async def fake_name(bot, group_id, user_id):
            return "甲"

        async def fake_describe(bot, url, file):
            return "一只虫子"

        async def fake_handle(uid, text, vision_desc="", batch_summary="", is_group=False,
                              user_transcript="", **kwargs):
            captured.update(transcript=user_transcript, vision=vision_desc,
                            address_note=kwargs.get("group_address_note"))
            return "在呢"

        async def fake_summarize(msgs):
            return ""

        async def fake_gate(client, hist, batch, thread_note=""):
            return True

        async def fake_pick(client, reply, avoid_groups=None, **kwargs):
            return None

        async def fake_send(win_, content):
            pass

        monkeypatch.setattr(cw, "_get_sender_name", fake_name)
        monkeypatch.setattr(cw, "_describe_image_src", fake_describe)
        monkeypatch.setattr(cw, "should_reply_in_group", fake_gate)
        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)
        monkeypatch.setattr(cw, "_get_clients", lambda: (object(), None))
        monkeypatch.setattr(cw, "pick_sticker", fake_pick)
        monkeypatch.setattr(cw, "_sticker_state", {})
        monkeypatch.setattr(cw, "_send", fake_send)
        monkeypatch.setattr(cw.group_memory, "upsert_members", lambda *a, **k: None)

        await cw._flush(win)

        assert captured["transcript"] == "[1] 甲：看这个 [图片：一只虫子]"
        # 未点名：一个字都不注（旧版会注“本批无人点名”，正是元回复的根）
        assert captured["address_note"] == ""


class TestGroupReplyTag:
    """群聊 <reply:编号>：映射到本批消息的 QQ message_id，标签必须从正文剥掉。"""

    @pytest.mark.parametrize("generated,expected_text,expected_mid", [
        ("<reply:1>[1]在呢", "在呢", "12345"),
        ("<reply:1>先说这句。<reply:6>十点半没回消息就训。", "先说这句。十点半没回消息就训。", "12345"),
        (r"\<reply ： １>在呢＜reply:6＞", "在呢", "12345"),
        ("[1] 灰泽满：先说这句。[2] 灰泽满：还有一句。［３］ 灰泽满Hazel: 最后一句。",
         "先说这句。还有一句。最后一句。", ""),
        ("原话是「[2] 灰泽满：晚安」。那我选[3]。", "原话是「[2] 灰泽满：晚安」。那我选[3]。", ""),
        ("<reply:6>在呢<reply:1>", "在呢", ""),
        ("<reply:1><reply:6>", "", ""),
        (core.Reply("在呢", {"group_reply_index": 1, "voice": True, "sticker": "开心"}), "在呢", "12345"),
    ])
    async def test_reply_tag_maps_and_strips(self, monkeypatch, generated, expected_text, expected_mid):
        win = cw._UserWindow("g3")
        win.is_private = False
        win.pending = [("u1", "在吗", [])]
        win.pending_meta = [{"ts": time.time() - 180, "message_id": "12345"}]
        captured = {}

        async def fake_name(bot, group_id, user_id):
            return "甲"

        async def fake_gate(client, hist, batch, thread_note=""):
            return True

        async def fake_handle(uid, text, vision_desc="", batch_summary="", is_group=False,
                              user_transcript="", **kwargs):
            captured["transcript"] = user_transcript
            return generated

        async def fake_summarize(msgs):
            return ""

        async def fake_sticker(win_, reply, *, context, preferred_group):
            captured["preferred_group"] = preferred_group

        async def fake_send(win_, content, reply_mid=""):
            captured.update(content=content, mid=reply_mid)

        async def unexpected_voice(*_args):
            pytest.fail("带有效引用的群聊回复应走引用文本发送")

        def fake_log_turn(_target, _group, _user, reply, **_kwargs):
            captured["logged"] = reply

        monkeypatch.setattr(cw, "_get_sender_name", fake_name)
        monkeypatch.setattr(cw, "should_reply_in_group", fake_gate)
        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)
        monkeypatch.setattr(cw, "_get_clients", lambda: (object(), None))
        monkeypatch.setattr(cw, "_maybe_send_sticker", fake_sticker)
        monkeypatch.setattr(cw, "SPLIT_REPLY_ENABLED", False)
        monkeypatch.setattr(cw, "should_voice", lambda *_args, **_kwargs: isinstance(generated, core.Reply))
        monkeypatch.setattr(cw, "send_voice", unexpected_voice)
        monkeypatch.setattr(cw, "_send", fake_send)
        monkeypatch.setattr(cw, "log_turn", fake_log_turn)
        monkeypatch.setattr(cw.group_memory, "upsert_members", lambda *a, **k: None)
        monkeypatch.setattr(cw.group_memory, "add_event", lambda *a, **k: None)

        await cw._flush(win)

        # 相对时间：180 秒 → 3分钟前
        assert captured["transcript"] == "[1] 甲（3分钟前）：在吗"
        assert captured.get("content", "") == expected_text
        assert captured.get("logged", "") == expected_text
        assert captured.get("mid", "") == expected_mid
        if isinstance(generated, core.Reply):
            assert captured["preferred_group"] == "开心"

    """被打断的批次不能丢（2026-10-20「跑步呀」事故）。

    旧实现一进 `_flush` 就把 pending 清空；新消息取消回复任务时，那批已经被取走 →
    既不回复也不进记忆/聊天记录。现在改成“回复生成并记录之后才提交”，
    被取消就把消息留在队列里，等下一批一起处理。
    """

    async def test_cancelled_flush_keeps_messages(self, monkeypatch):
        win = cw._UserWindow("u1")
        win.pending = [("u1", "跑步呀", [])]
        started, block = asyncio.Event(), asyncio.Event()

        async def slow_handle(uid, text, **kwargs):
            started.set()
            await block.wait()
            return "在呢"

        async def fake_summarize(msgs):
            return ""

        monkeypatch.setattr(cw, "handle_chat", slow_handle)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)

        task = asyncio.create_task(cw._flush(win))
        await started.wait()
        assert win.pending == [("u1", "跑步呀", [])], "处理中不能提前清队列"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert win.pending == [("u1", "跑步呀", [])], "取消后必须留在队列里等下一批"

    async def test_next_flush_batches_interrupted_message(self, monkeypatch):
        win = cw._UserWindow("u1")
        win.pending = [("u1", "跑步呀", []), ("u1", "你忘了吗", [])]
        captured = {}

        async def fake_handle(uid, text, **kwargs):
            captured["text"] = text
            return "在呢"

        async def fake_summarize(msgs):
            return ""

        async def fake_pick(client, reply, avoid_groups=None, **kwargs):
            return None

        async def fake_send(win_, content):
            pass

        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)
        monkeypatch.setattr(cw, "_get_clients", lambda: (object(), None))
        monkeypatch.setattr(cw, "pick_sticker", fake_pick)
        monkeypatch.setattr(cw, "_sticker_state", {})
        monkeypatch.setattr(cw, "_send", fake_send)

        await cw._flush(win)
        assert captured["text"] == "跑步呀\n你忘了吗", "被打断的那句要和下一句一起处理"
        assert win.pending == [], "处理完要提交，不能留到下轮重答"

    async def test_group_skip_commits_batch(self, monkeypatch):
        win = cw._UserWindow("g1")
        win.is_private = False
        win.pending = [("u1", "嗯", [])]

        async def fake_gate(client, hist, batch, thread_note=""):
            return False

        async def fake_summarize(msgs):
            return ""

        async def fake_name(bot, gid, uid):
            return "甲"

        monkeypatch.setattr(cw, "should_reply_in_group", fake_gate)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)
        monkeypatch.setattr(cw, "_get_sender_name", fake_name)
        monkeypatch.setattr(cw, "_get_clients", lambda: (object(), None))
        monkeypatch.setattr(cw.group_memory, "upsert_members", lambda *a, **k: None)

        await cw._flush(win)
        assert win.pending == [], "判定不接也要提交，不能下一轮再判一遍"

    async def test_meta_silence_commits_without_sending(self, monkeypatch):
        win = cw._UserWindow("g1")
        win.is_private = False
        win.pending = [("u1", "大疲", [])]
        sent = []

        async def fake_handle(uid, text, **kwargs):
            return ""   # handle_chat 判定是“没点我/潜水”式元回复后会返回空串

        async def fake_gate(client, hist, batch, thread_note=""):
            return True

        async def fake_name(bot, gid, uid):
            return "甲"

        async def fake_summarize(msgs):
            return ""

        async def fake_send(win_, content):
            sent.append(content)

        monkeypatch.setattr(cw, "handle_chat", fake_handle)
        monkeypatch.setattr(cw, "should_reply_in_group", fake_gate)
        monkeypatch.setattr(cw, "summarize_batch", fake_summarize)
        monkeypatch.setattr(cw, "_get_sender_name", fake_name)
        monkeypatch.setattr(cw, "_get_clients", lambda: (object(), None))
        monkeypatch.setattr(cw, "_send", fake_send)
        monkeypatch.setattr(cw.group_memory, "upsert_members", lambda *a, **k: None)

        await cw._flush(win)
        assert sent == [], "元回复不能发出去"
        assert win.pending == [], "这批已经处理完（当作没说），要提交"


class TestStickerTopicAndTurns:
    """2026-10-24 双闸：同一话题只一张；发过之后 5 轮内不再发。"""

    async def _setup(self, monkeypatch, topic_box):
        win = cw._UserWindow("u1")
        win.bot = _StickerBot()
        monkeypatch.setattr(cw, "_sticker_state", {})
        monkeypatch.setattr(cw, "_get_clients", lambda: (object(), None))
        monkeypatch.setattr(cw, "log_event", lambda *a, **k: None)
        monkeypatch.setattr(cw.session_memory, "get_session",
                            lambda uid: {"topic_since": topic_box["v"]})
        calls = []

        async def fake_pick(client, reply, avoid_groups=None, **kwargs):
            calls.append(1)
            return {"id": "s1", "file": "x.png", "group": "无语"}

        monkeypatch.setattr(cw, "pick_sticker", fake_pick)
        return win, calls

    async def test_same_topic_second_is_skipped(self, monkeypatch):
        box = {"v": "topic-1"}
        win, calls = await self._setup(monkeypatch, box)
        await cw._maybe_send_sticker(win, "无语了")
        assert cw._sticker_block_reason(cw._sticker_st(win.target_id), box["v"]) == "topic_used"
        await cw._maybe_send_sticker(win, "无语了")
        assert len(calls) == 1, "同一话题第二次不该再判定/发送"

    async def test_new_topic_still_blocked_for_five_turns(self, monkeypatch):
        box = {"v": "topic-1"}
        win, calls = await self._setup(monkeypatch, box)
        await cw._maybe_send_sticker(win, "无语了")
        box["v"] = "topic-2"
        state = cw._sticker_st(win.target_id)
        for turns in range(5):                 # 发后 5 轮：只走冷却，不问模型
            assert cw._sticker_block_reason(state, box["v"]) == "cooldown"
            assert state["turns"] == turns      # 提示组装查询资格时不计轮
            await cw._maybe_send_sticker(win, "无语了")
        assert len(calls) == 1
        assert cw._sticker_block_reason(state, box["v"]) == ""
        await cw._maybe_send_sticker(win, "无语了")   # 第 6 轮才允许
        assert len(calls) == 2

    async def test_same_topic_never_resets_after_turns(self, monkeypatch):
        box = {"v": "topic-1"}
        win, calls = await self._setup(monkeypatch, box)
        await cw._maybe_send_sticker(win, "无语了")
        for _ in range(8):
            await cw._maybe_send_sticker(win, "无语了")
        assert len(calls) == 1, "同一话题不该因为过了几轮就再发"


class _StickerBot:
    async def send_private_msg(self, **kwargs):
        pass

    async def send_group_msg(self, **kwargs):
        pass


async def test_no_second_vision_budget_after_successful_download(monkeypatch):
    from unittest.mock import AsyncMock
    from src.plugins.chatbot import chat_window as cw

    bot = AsyncMock()
    monkeypatch.setattr(cw, "get_vision_client", lambda: object())
    monkeypatch.setattr(cw, "_read_image_bytes", AsyncMock(return_value=b"image"))
    monkeypatch.setattr(cw, "describe_image_bytes", AsyncMock(return_value=""))
    assert await cw._describe_image_src(bot, "https://example.invalid/a", "file") == ""
    bot.get_image.assert_not_awaited()
