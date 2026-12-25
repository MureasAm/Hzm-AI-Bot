# -*- coding: utf-8 -*-
"""主动发言：把动态/微博转成"她会主动说的那句话"。

**这条路的兜底方向和前面两个都不一样**：
- 接话门判不出来 → 放行（该说时不说更难发现）
- 表情包判不出来 → 不发（发错比不发难看）
- 主动发言 → 返回 None，**由调用方退回原来的通知模板**（信息不能丢：
  粉丝本来就该知道她发动态了，只是形式换了）

所以这里要钉住的是：**任何失败都必须干净地返回 None**，绝不能吐出半截话
或者抛异常把整个监听循环带崩。
"""
import asyncio
from types import SimpleNamespace

import pytest

from src.plugins.chatbot import proactive
from src.plugins.chatbot import core
from src.plugins.chatbot import reply_evidence
from src.plugins.chatbot.proactive import compose_proactive, proactive_enabled
from src.plugins.chatbot.retrieval import RetrievalItem


class _StubClient:
    def __init__(self, content=None, exc=None):
        self._content, self._exc = content, exc
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        if self._exc:
            raise self._exc
        return SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content=self._content), finish_reason="stop")
        ])


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    monkeypatch.delenv("PROACTIVE", raising=False)
    monkeypatch.delenv("PROACTIVE_JUDGE", raising=False)

    # 不打网络：客户端打桩，检索直接返回空（风格样本那条路本来就允许失败）
    monkeypatch.setattr(proactive, "_get_clients",
                        lambda: (_StubClient(content='{"unused": 1}'), object()))
    # 单测统一走主链桩；主回复专用链的选路由生产配置负责
    monkeypatch.setattr(proactive, "reply_enabled", lambda: False)

    # 检索现在在 core.gather_retrieval 里（主动发言走主链路），所以打桩打在 core 上
    async def _no_embed(*a, **k):
        return [0.0]
    monkeypatch.setattr(core, "embed_query", _no_embed)


def _with_llm(monkeypatch, content=None, exc=None):
    monkeypatch.setattr(proactive, "_get_clients",
                        lambda: (_StubClient(content=content, exc=exc), object()))


class TestToggle:
    def test_enabled_by_default(self):
        assert proactive_enabled() is True

    def test_can_be_disabled(self, monkeypatch):
        monkeypatch.setenv("PROACTIVE", "0")
        assert proactive_enabled() is False

    @pytest.mark.asyncio
    async def test_disabled_returns_none(self, monkeypatch):
        monkeypatch.setenv("PROACTIVE", "0")
        _with_llm(monkeypatch, content="随便说点什么")
        assert await compose_proactive("今天发了个动态") is None


class TestGenerate:
    @pytest.mark.asyncio
    async def test_returns_her_sentence(self, monkeypatch):
        _with_llm(monkeypatch, content="灰泽满今天收拾到半夜，累死了。")
        out = await compose_proactive("收拾房间收拾到现在", "B站")
        assert out == "灰泽满今天收拾到半夜，累死了。"

    @pytest.mark.asyncio
    async def test_null_means_not_suitable(self, monkeypatch):
        # 纯转发/抽奖这类：模型判不适合，调用方据此退回通知模板
        _with_llm(monkeypatch, content="NULL")
        assert await compose_proactive("【转发抽奖】关注我抽一台手机") is None

    @pytest.mark.asyncio
    async def test_null_is_case_insensitive(self, monkeypatch):
        _with_llm(monkeypatch, content="null")
        assert await compose_proactive("转发微博") is None

    @pytest.mark.asyncio
    async def test_strips_quotes_and_wrapping(self, monkeypatch):
        # 模型爱给整句加引号；带引号发出去很怪
        _with_llm(monkeypatch, content="“你们在干嘛呢。”")
        assert await compose_proactive("随便发点啥") == "你们在干嘛呢。"

    @pytest.mark.asyncio
    async def test_keeps_only_first_line(self, monkeypatch):
        # 偶尔会多写一句解释——私聊里蹦出一大段很出戏
        _with_llm(monkeypatch, content="睡了，晚安。\n（这句是解释为什么要睡了）")
        assert await compose_proactive("发了个晚安动态") == "睡了，晚安。"

    @pytest.mark.asyncio
    async def test_planning_output_is_dropped(self, monkeypatch):
        # 主动发言没有主回复的重写兜底：命中规划/旁白就整条不发，退回原文通知
        _with_llm(monkeypatch, content="这句先接住，系统要求尽量别再叫名字，灰泽满可以回：那就好。")
        assert await compose_proactive("今天发了个动态") is None

    @pytest.mark.asyncio
    async def test_empty_content_returns_none(self, monkeypatch):
        _with_llm(monkeypatch, content="有内容也不该走到这")
        assert await compose_proactive("   ") is None


class TestFailSafe:
    """失败必须干净地返回 None——监听循环不能被一次生成失败带崩。"""

    @pytest.mark.asyncio
    async def test_llm_error_returns_none(self, monkeypatch):
        _with_llm(monkeypatch, exc=RuntimeError("connection reset"))
        assert await compose_proactive("今天发了个动态") is None

    @pytest.mark.asyncio
    async def test_empty_body_returns_none(self, monkeypatch):
        # 思考模式吃光 max_tokens → content 空串 → extract_chat_content 抛错
        _with_llm(monkeypatch, content="")
        assert await compose_proactive("今天发了个动态") is None

    @pytest.mark.asyncio
    async def test_retrieval_failure_does_not_block(self, monkeypatch):
        """风格样本检索挂了，不该连累整条主动发言。"""
        _with_llm(monkeypatch, content="睡不着，随便说点啥。")

        async def _boom(*a, **k):
            raise RuntimeError("embedding 服务抖了")
        monkeypatch.setattr(core, "embed_query", _boom)

        assert await compose_proactive("深夜发了条动态") == "睡不着，随便说点啥。"


class TestPromptContent:
    def test_prompt_forbids_broadcast_tone(self):
        p = proactive.PROACTIVE_PROMPT
        assert "别像播报" in p          # 核心诉求：不是发公告
        assert "NULL" in p              # 不适合要能说出来
        assert "灰泽满" in p             # 自称习惯

    def test_prompt_forbids_converting_relative_time(self):
        """时间是"照原文搬"，不许换算成钟点。

        2026-10-11 真实发出：动态写"10分钟后来玩会儿游戏吧"，她说成"十点后来玩会儿游戏嘛"
        ——把 19:55 说成了 22:00，粉丝按错的时间等了俩小时。这条规则就是为它加的。
        """
        p = proactive.PROACTIVE_PROMPT
        assert "照原文" in p and "别自己改" in p
        assert "10分钟" in p             # 真实踩坑例（改提示词时别把这条经验弄丢）

    def test_prompt_distinguishes_public_post_from_private_dialogue(self):
        """2026-12-17 翻车：「明天。。再见。。」→「明天再聊啦，灰泽满这会儿先不说了。」

        动态是面向所有人的公开通知，输出是私聊里告诉绿冻；不能把原文当台词续写成对话。
        2026-12-24 起用「粉丝视角理解公开动态 → 人设转私聊」框定，信息不足允许照抄或 NULL。
        """
        p = proactive.PROACTIVE_PROMPT
        assert "粉丝的视角" in p and "公开动态" in p
        assert "照抄原文" in p and "信息不足" in p

    def test_prompt_has_no_sample_sentences_to_copy(self):
        """prompt 里**不许再有"该说哪句话"的整句范例**——有就会被逐字抄。

        2026-10-14 三版对照（`scripts/proactive_ab.py`，真实动态跑 10 条）：
        - 原版（2 条正例）→ "睡了，你也早点睡🌙"、"明天18:00来玩啊，别迟到"（逐字抄）
        - 无正例         → 三次报障都消失，同一动态两次输出还不一样
        - **多加正例版** → 新例句被原样吐出来两次（"不是，这早饭也太万圣节了"／
          "行，21:30，别又说灰泽满鸽"）→ **加正例只会让抄得更准**
        钉的是**机制**（有例句就会抄），不是那几句话本身：往后再有人想加"正例"，
        先想清楚它是落进数据层还是落进这里。
        """
        p = proactive.PROACTIVE_PROMPT
        for bad in ("睡了，你也早点睡", "明天来玩啊，别迟到", "晚上来打游戏回回血",
                    "不是，这早饭也太万圣节了"):
            assert bad not in p

    def test_prompt_says_it_is_a_private_rewrite_not_a_reply(self):
        """⚠️ 任务定义（用户 2026-10-14 明确）：**把这条内容换成私聊口气讲一遍**。

        发两条是有意的：① 原文通知（信息兜底）② 这句（同样的信息，她的口气）。
        所以这句**该复述内容**，不该是对内容的评论/回应。
        （我一度改成"不用复述、补一句反应"，用户否掉了。）
        """
        p = proactive.PROACTIVE_PROMPT
        assert "私聊里跟绿冻说话的口气" in p
        assert "不是对它的评论" in p

    def test_prompt_says_combine_text_and_image(self):
        """2026-11-11：有配图时正文和图一起组织这句话，不再只当"⬇️"的指代目标。"""
        p = proactive.PROACTIVE_PROMPT
        assert "正文和配图一起看" in p

    def test_prompt_keeps_the_no_invention_rule(self):
        """原文里没有的不许补——这条是原版就有的经验（"写稿"那例），改版时别弄丢。

        2026-12-24 瘦身后由「信息不足可以原样照抄或不说，别硬编具体的事」承担；新踩坑是
        「写完了…终于写完了…」被编成「《乌色月》的稿子」。
        """
        p = proactive.PROACTIVE_PROMPT
        assert "一个字也别补" in p
        assert "不知道她在说什么" in p

    def test_prompt_does_not_call_injected_time_an_invention(self):
        """⚠️ 反例：**"她提了时间"不等于"她编了时间"**。

        主动发言这条路会注入【当前时间】（含澳洲当地时间），所以"这个点还没睡"是**真事实**。
        2026-10-14 我曾把"凌晨两点还没睡的"当成编造写进 prompt，当天验证后撤回——
        这条用例把那个错误结论钉在门外，免得下次又有人照抄回去。
        """
        assert "凌晨两点" not in proactive.PROACTIVE_PROMPT


class _TwoStepClient:
    """一次 compose 要调**两次** LLM：先判"说不说得清"，再生成。

    按 prompt 内容分派（判官问句里有"够不够撑起"），不靠调用顺序——
    以后中间再加一步也不会把用例测歪。
    """

    def __init__(self, judge='{"enough": true}', gen="明天来玩啊", judge_exc=None):
        self.judge, self.gen, self.judge_exc = judge, gen, judge_exc
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        prompt = kwargs["messages"][-1]["content"]
        is_judge = "够不够撑起" in prompt
        if is_judge and self.judge_exc:
            raise self.judge_exc
        content = self.judge if is_judge else self.gen
        return SimpleNamespace(choices=[
            SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")
        ])


class TestContentJudge:
    """开口前的第一道闸：内容**说不说得清**。

    用户 2026-09-27 报：她微博写"写不完了"，直播里说的其实是"作业写不完了"——
    单独看连"写什么"都不知道，硬说一句只会说歪或说空，不如不说。
    """

    def _with(self, monkeypatch, judge, gen="明天来玩啊"):
        monkeypatch.setattr(proactive, "_get_clients",
                            lambda: (_TwoStepClient(judge=judge, gen=gen), object()))

    async def test_unclear_content_skips_generation(self, monkeypatch):
        self._with(monkeypatch, judge='{"enough": false, "why": "缺了写什么"}')
        assert await compose_proactive("写不完了", "微博") is None

    async def test_clear_content_still_generates(self, monkeypatch):
        # 短但完整（"今天好累"）不该被这条判据误杀
        self._with(monkeypatch, judge='{"enough": true}')
        assert await compose_proactive("今天好累", "微博") == "明天来玩啊"

    async def test_fenced_json_tolerated(self, monkeypatch):
        self._with(monkeypatch, judge='```json\n{"enough": false}\n```')
        assert await compose_proactive("写不完了") is None

    async def test_judge_failure_fails_open(self, monkeypatch):
        # 判官挂了 → 放行照常生成（"该说时不说"比"多说一句"难发现）
        monkeypatch.setattr(proactive, "_get_clients",
                            lambda: (_TwoStepClient(judge_exc=RuntimeError("boom")), object()))
        assert await compose_proactive("写不完了") == "明天来玩啊"

    async def test_judge_garbage_fails_open(self, monkeypatch):
        self._with(monkeypatch, judge="我看不出来")
        assert await compose_proactive("写不完了") == "明天来玩啊"

    def test_enabled_by_default(self):
        assert proactive.judge_enabled() is True

    async def test_can_be_disabled(self, monkeypatch):
        monkeypatch.setenv("PROACTIVE_JUDGE", "0")
        self._with(monkeypatch, judge='{"enough": false}')
        assert await compose_proactive("写不完了") == "明天来玩啊"

    async def test_pure_punctuation_skipped_without_llm(self, monkeypatch):
        """纯符号内容**确定性拦掉**，不该调 LLM 判——能确定的事别多一次判错的机会。

        实测（2026-09-27）：交给判官时 "..." 会被判成"够"。
        """
        calls = []

        class _Boom(_TwoStepClient):
            async def create(self, **kwargs):
                calls.append(1)
                raise AssertionError("纯符号不该调 LLM")

        monkeypatch.setattr(proactive, "_get_clients", lambda: (_Boom(), object()))
        for text in ("...", "。。。", "？？", "😭"):
            assert await compose_proactive(text) is None
        assert calls == []

    def test_prompt_separates_short_from_incomplete(self):
        p = proactive.PROACTIVE_JUDGE_PROMPT
        assert "短但完整" in p    # 短 ≠ 缺：别把"晚安，明天见"也拦了
        assert "放行" in p        # 拿不准放行——全拦等于这个功能没了


class TestDescribeFirstImage:
    """配图描述：有图就读（2026-11-11 起不再等正文指图）。"""

    async def test_no_image_returns_empty(self):
        assert await proactive._describe_first_image(object(), None) == ""
        assert await proactive._describe_first_image(object(), []) == ""

    async def test_describes_first_image(self, tmp_path, monkeypatch):
        p = tmp_path / "a.jpg"
        p.write_bytes(b"fake-image")
        seen = {}

        async def fake_desc(client, data):
            seen["data"] = data
            return "一张深色游戏图标"
        monkeypatch.setattr(proactive, "describe_image_bytes", fake_desc)
        assert await proactive._describe_first_image(object(), [p]) == "一张深色游戏图标"
        assert seen["data"] == b"fake-image"

    async def test_failure_returns_empty_not_raises(self, tmp_path, monkeypatch):
        # 与判官并行跑，抛异常会连累整条生成 → 必须自己吞掉
        async def boom(client, data):
            raise RuntimeError("视觉服务抖了")
        monkeypatch.setattr(proactive, "describe_image_bytes", boom)
        assert await proactive._describe_first_image(object(), [tmp_path / "nope.jpg"]) == ""


class TestImageBlock:
    """配图要真的进提示词——这次翻车就是因为它没进去。"""

    def _client(self, captured, gen="晚上来打游戏回回血"):
        class _Client:
            def __init__(self):
                self.chat = self
                self.completions = self

            async def create(self, **kwargs):
                prompt = kwargs["messages"][-1]["content"]
                captured.append(prompt)
                content = ('{"enough": true}' if "够不够撑起" in prompt else gen)
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=content), finish_reason="stop")])
        return _Client()

    def _patch_desc(self, monkeypatch, desc):
        async def fake_desc(client, paths):
            return desc
        monkeypatch.setattr(proactive, "_describe_first_image", fake_desc)

    async def test_image_description_reaches_the_prompt(self, monkeypatch):
        captured = []
        monkeypatch.setattr(proactive, "_get_clients", lambda: (self._client(captured), object()))
        self._patch_desc(monkeypatch, "一个深色游戏图标，上面有白色文字")
        await compose_proactive("到这个⬇️里面鲨会儿人", "B站", image_paths=["x.jpg"])
        gen_prompt = captured[-1]
        assert "【这条的配图】" in gen_prompt
        assert "深色游戏图标" in gen_prompt
        assert "⬇️" in gen_prompt and "指的就是这张图" in gen_prompt

    async def test_no_image_no_block(self, monkeypatch):
        captured = []
        monkeypatch.setattr(proactive, "_get_clients", lambda: (self._client(captured), object()))
        self._patch_desc(monkeypatch, "不该出现")
        await compose_proactive("晚安，明天见", "B站")
        assert "【这条的配图】" not in captured[-1]

    async def test_image_read_even_when_content_does_not_point_at_it(self, monkeypatch):
        """有图就读（2026-11-11 用户定）：正文和图一起组织，不再只认"⬇️/这个"。"""
        calls = []

        async def spy(client, paths):
            calls.append(paths)
            return "一张图"
        monkeypatch.setattr(proactive, "_describe_first_image", spy)
        captured = []
        monkeypatch.setattr(proactive, "_get_clients", lambda: (self._client(captured), object()))

        await compose_proactive("今天下雨，出门记得带伞", "B站", image_paths=["x.jpg"])
        assert calls == [["x.jpg"]]              # 读了图
        assert "【这条的配图】" in captured[-1]
        assert "正文和配图是同一件事" in captured[-1]

    @pytest.mark.parametrize("text", [
        "到这个⬇️里面鲨会儿人", "图里那个是什么", "看这个配图", "👇的链接",
    ])
    async def test_image_read_when_content_points_at_it(self, monkeypatch, text):
        calls = []

        async def spy(client, paths):
            calls.append(paths)
            return "一张图"
        monkeypatch.setattr(proactive, "_describe_first_image", spy)
        captured = []
        monkeypatch.setattr(proactive, "_get_clients", lambda: (self._client(captured), object()))

        await compose_proactive(text, "B站", image_paths=["x.jpg"])
        assert calls == [["x.jpg"]]
        assert "【这条的配图】" in captured[-1]

    async def test_image_description_failure_still_generates(self, monkeypatch):
        captured = []
        monkeypatch.setattr(proactive, "_get_clients", lambda: (self._client(captured), object()))

        async def boom(client, paths):
            return ""          # _describe_first_image 失败时就是这个行为
        monkeypatch.setattr(proactive, "_describe_first_image", boom)
        out = await compose_proactive("写完了…终于写完了…", "B站", image_paths=["x.jpg"])
        assert out == "晚上来打游戏回回血"
        assert "【这条的配图】" not in captured[-1]

    def test_prompt_forbids_inventing_missing_info(self):
        p = proactive.PROACTIVE_PROMPT
        assert "一个字也别补" in p        # 不许编内容里没有的对象（"写稿"那次）
        assert "配图" in p               # 指代只指向配图
        assert "只挑一件说" in p          # 两件事揉不清就只说一件

    def test_prompt_does_not_override_self_reference(self):
        """提示词**不许规定自称**——那是人设文件的事（黄金律：素材层解决）。

        踩坑（2026-09-29）：为了压住"第三人称旁白"，我在这里写过
        「自称用"我"最自然」——等于把 system_prompt 的【自我称呼】覆盖掉，
        于是主动发言开始冒"陪我回回血"（正常聊天里她从不用"我"）。
        实测：把那段整段删掉后，只靠人设骨架 + 风格样本，8 次里 0 次出现"我"。
        """
        p = proactive.PROACTIVE_PROMPT
        assert '自称用"我"最自然' not in p     # 覆盖人设的那句必须没了
        assert "不要用" not in p               # 也不该反过来立一条硬规矩
        assert "人设" in p or "自我称呼" in p   # 只留一句"交给谁管"的指路


class _RecordingClient:
    """记录每次调用收到的 messages，便于断言注入了什么。"""

    def __init__(self, gen="陪灰泽满缓缓"):
        self.calls = []
        self.chat = self
        self.completions = self
        self.gen = gen

    async def create(self, **kwargs):
        self.calls.append(kwargs["messages"])
        prompt = kwargs["messages"][-1]["content"]
        content = ('{"enough": true}' if "够不够撑起" in prompt else self.gen)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=content), finish_reason="stop")])


class TestTrailingEmoji:
    """原文带 emoji → 她这句话结尾也带一个。

    她发动态爱带 emoji（🌙💤📑🥺😭），但聊天样本里一个都没有（那批是直播口语转写，
    说话打不出 emoji）——所以用**确定性**做法：照抄原文那一个，不靠提示词、不自造。
    """

    @pytest.mark.parametrize("src,reply,expect", [
        ("晚安💤", "睡了，你也早点睡", "睡了，你也早点睡💤"),
        ("晚安🌙 （又熬夜了…", "又熬夜了，明天见", "又熬夜了，明天见🌙"),
        ("上午好 今天学校事情临时有点多📑 应该是不播了", "今天有点事，应该不播了", "今天有点事，应该不播了📑"),
        ("好了提前晚安大家😭", "这就去躺着了", "这就去躺着了😭"),
    ])
    def test_emoji_goes_to_the_end(self, src, reply, expect):
        assert proactive.ensure_trailing_emoji(reply, src) == expect

    def test_no_emoji_no_change(self):
        assert proactive.ensure_trailing_emoji("睡了", "晚安，明天见") == "睡了"

    def test_already_used_not_duplicated(self):
        assert proactive.ensure_trailing_emoji("睡了💤明天见", "晚安💤") == "睡了💤明天见"

    def test_arrow_is_not_an_emoji(self):
        # "到这个⬇️里面鲨会儿人" 的箭头是**指代配图的标记**，带进她的话里就是乱码
        assert proactive.ensure_trailing_emoji("去图里鲨会儿人", "写到累了会到这个⬇️里面鲨会儿人") == "去图里鲨会儿人"

    def test_first_emoji_wins_over_trailing_tag(self):
        # "📦…🔗"：结尾那个往往属于链接/标签，取第一个跟主句绑的
        src = "刚收到一个快递📦里面是草本肥皂（怎么还没收到砍一刀链接🔗）"
        assert proactive.ensure_trailing_emoji("收到个怪肥皂", src) == "收到个怪肥皂📦"

    async def test_applied_in_compose(self, monkeypatch):
        class _C(_TwoStepClient):
            pass
        monkeypatch.setattr(proactive, "_get_clients",
                            lambda: (_C(gen="又熬夜了，明天见"), object()))
        out = await compose_proactive("晚安🌙 （又熬夜了…", "B站")
        assert out == "又熬夜了，明天见🌙"


class _FakeBot:
    def __init__(self):
        self.sent = []

    async def send_private_msg(self, user_id, message):
        self.sent.append((user_id, message))
        return {"message_id": len(self.sent)}


class TestDeliverProactiveVoice:
    """主动发言：语音优先、失败/不适合退回文字；不推原文（2026-10-23）。"""

    async def test_voice_success_sends_voice_then_images(self, monkeypatch):
        from src.plugins.chatbot import voice

        calls = []

        async def fake_voice(bot, target, is_private, text):
            calls.append((target, is_private, text))
            return True

        monkeypatch.setattr(voice, "send_voice", fake_voice)
        bot = _FakeBot()
        mode = await proactive.deliver_proactive(
            bot, 123, "今晚18:00见，亲亲", image_paths=["a.jpg"], voice=True)
        assert mode == "voice"
        assert calls and calls[0][2].find("十八点") >= 0
        assert len(bot.sent) == 1
        assert [seg.type for seg in bot.sent[0][1]] == ["image"]
        [turn] = reply_evidence.recall_turns("123", role="assistant")
        assert turn["reply"] == voice._tts_text(calls[0][2])
        assert turn["parts"][0]["modality"] == "voice"

    async def test_voice_failure_falls_back_to_text_with_images(self, monkeypatch):
        from src.plugins.chatbot import voice

        async def fake_voice(*a, **k):
            return False

        monkeypatch.setattr(voice, "send_voice", fake_voice)
        bot = _FakeBot()
        mode = await proactive.deliver_proactive(
            bot, 123, "晚安", image_paths=["a.jpg"], voice=True)
        assert mode == "text"
        assert len(bot.sent) == 1
        assert [seg.type for seg in bot.sent[0][1]] == ["text", "image"]

    async def test_unspeakable_text_skips_voice(self, monkeypatch):
        from src.plugins.chatbot import voice

        calls = []

        async def fake_voice(*a, **k):
            calls.append(1)
            return True

        monkeypatch.setattr(voice, "send_voice", fake_voice)
        bot = _FakeBot()
        mode = await proactive.deliver_proactive(
            bot, 123, "在QQ上看，18:00见", voice=True)
        assert mode == "text" and calls == []
        assert bot.sent[0][1].extract_plain_text() == "在QQ上看，18:00见"

    async def test_plain_text_path(self):
        bot = _FakeBot()
        mode = await proactive.deliver_proactive(bot, 123, "原文通知", voice=False)
        assert mode == "text"
        assert [seg.type for seg in bot.sent[0][1]] == ["text"]
        [turn] = reply_evidence.recall_turns("123", role="assistant")
        assert turn["reply"] == "原文通知"
        assert turn["parts"][0]["message_id"] == "1"


class TestImageMemoryNote:
    """主动发「正文 + 配图」时，短期记忆要记下“她发了图”及其描述。

    旧版只 append_bot_message(text)，下一轮对方聊到图，她的历史里只有一句正文，
    完全不知道自己发过图。
    """

    async def test_image_note_recorded_in_memory(self, monkeypatch):
        recorded = []

        async def fake_desc(vision_client, image_paths):
            return "一只白猫趴在窗台上"

        monkeypatch.setattr(proactive, "_describe_first_image", fake_desc)
        monkeypatch.setattr(proactive, "append_bot_message",
                            lambda uid, text: recorded.append((uid, text)))
        bot = _FakeBot()
        stats = await proactive.broadcast_proactive(
            bot, [1, 2], "看看这个", image_paths=["a.jpg", "b.jpg"])
        assert stats["text"] == 2
        assert len(recorded) == 2
        assert recorded[0][0] == "1"
        assert recorded[0][1].startswith("[发了2张图片：一只白猫趴在窗台上]")
        assert recorded[0][1].endswith("看看这个")

    async def test_no_image_note_without_images(self, monkeypatch):
        recorded = []
        monkeypatch.setattr(proactive, "append_bot_message",
                            lambda uid, text: recorded.append((uid, text)))
        bot = _FakeBot()
        await proactive.broadcast_proactive(bot, [1], "今晚播")
        assert recorded == [("1", "今晚播")]


class TestBroadcastProactive:
    """300 人群发：TTS 只合成一次 + 有界并发（2026-10-24）。"""

    async def test_synthesizes_once_and_sends_with_bounded_concurrency(self, monkeypatch):
        from src.plugins.chatbot import voice

        synth = []
        sends = []
        active = {"n": 0, "max": 0}
        recorded = []

        async def fake_synth(text):
            synth.append(text)
            return "x.wav"

        async def fake_send_file(bot, uid, is_private, wav):
            active["n"] += 1
            active["max"] = max(active["max"], active["n"])
            await asyncio.sleep(0.01)
            sends.append(uid)
            active["n"] -= 1
            return True

        monkeypatch.setattr(voice, "synthesize_voice", fake_synth)
        monkeypatch.setattr(voice, "send_voice_file", fake_send_file)
        monkeypatch.setattr(proactive, "append_bot_message",
                            lambda uid, text: recorded.append(uid))
        monkeypatch.setenv("PROACTIVE_PUSH_CONCURRENCY", "2")
        bot = _FakeBot()
        stats = await proactive.broadcast_proactive(
            bot, [1, 2, 3, 4, 5, 6], "今晚播", image_paths=["a.jpg"], voice=True)
        assert stats["voice"] == 6 and stats["failed"] == 0
        assert len(synth) == 1, "同一句话只该合成一次"
        assert len(sends) == 6
        assert active["max"] <= 2, "并发必须受上限约束"
        assert len(recorded) == 6
        assert len(bot.sent) == 6, "每人一张配图"

    async def test_voice_failure_falls_back_to_text(self, monkeypatch):
        from src.plugins.chatbot import voice

        async def fake_synth(text):
            return "x.wav"

        async def fake_send_file(*a, **k):
            return False

        monkeypatch.setattr(voice, "synthesize_voice", fake_synth)
        monkeypatch.setattr(voice, "send_voice_file", fake_send_file)
        monkeypatch.setattr(proactive, "append_bot_message", lambda *a: None)
        class PartiallyFailingBot(_FakeBot):
            async def send_private_msg(self, user_id, message):
                if user_id == "3":
                    raise RuntimeError("QQ 发送失败")
                return await super().send_private_msg(user_id, message)

        bot = PartiallyFailingBot()
        stats = await proactive.broadcast_proactive(
            bot, [1, 2, 3], "今晚播", voice=True)
        assert stats["text"] == 2 and stats["voice"] == 0 and stats["failed"] == 1
        assert len(bot.sent) == 2
        for user_id in ("1", "2"):
            [turn] = reply_evidence.recall_turns(user_id, role="assistant")
            assert turn["reply"] == "今晚播" and turn["parts"][0]["modality"] == "text"
        assert reply_evidence.recall_turns("3", role="assistant") == []

    async def test_unspeakable_text_skips_synthesis(self, monkeypatch):
        from src.plugins.chatbot import voice

        calls = []

        async def fake_synth(text):
            calls.append(1)
            return "x.wav"

        monkeypatch.setattr(voice, "synthesize_voice", fake_synth)
        monkeypatch.setattr(proactive, "append_bot_message", lambda *a: None)
        bot = _FakeBot()
        stats = await proactive.broadcast_proactive(
            bot, [1, 2], "B站18:00见", voice=True)
        assert calls == [] and stats["text"] == 2
        assert all(message.extract_plain_text() == "B站18:00见" for _, message in bot.sent)


class TestPersonalization:
    """主动发言按用户记忆里的称呼替换“你/绿冻”（2026-12-24）。"""

    def test_replaces_recipient_pronouns(self):
        assert proactive.personalize_message(
            "灰泽满去睡了，你也早点睡吧", "小明") == "灰泽满去睡了，小明也早点睡吧"
        assert proactive.personalize_message("绿冻快去睡觉吧", "小明") == "小明快去睡觉吧"
        assert proactive.personalize_message("晚安呀，绿冻", "小明") == "晚安呀，小明"

    def test_keeps_plural_and_falls_back_when_no_name(self):
        assert proactive.personalize_message("你们早点睡", "小明") == "你们早点睡"
        assert proactive.personalize_message("绿冻们晚安", "小明") == "绿冻们晚安"
        assert proactive.personalize_message("你也早点睡", "") == "你也早点睡"

    def test_single_pass_does_not_rewrite_name_itself(self):
        assert proactive.personalize_message("你早点睡", "小你") == "小你早点睡"

    def test_user_address_name_priority_and_address_terms(self, monkeypatch):
        records = [
            {"kind": "fact", "key": "address_terms", "value": "学长、机长", "status": "confirmed"},
            {"kind": "fact", "key": "preferred_name", "value": "木槿", "status": "confirmed"},
        ]
        monkeypatch.setattr(core, "_MEMORY_V2_STORE",
                            SimpleNamespace(usable_address_records=lambda uid: records))
        assert core.user_address_name("1") == "木槿"

        records = [{"kind": "fact", "key": "address_terms",
                    "value": "学长、机长", "status": "confirmed"}]
        assert core.user_address_name("1") == "学长"

        monkeypatch.setattr(core, "_MEMORY_V2_STORE",
                            SimpleNamespace(usable_address_records=lambda uid: []))
        assert core.user_address_name("1") == ""

    async def test_broadcast_personalizes_text_and_memory(self, monkeypatch):
        recorded = []
        monkeypatch.setattr(proactive, "user_address_name",
                            lambda uid: {"1": "小明", "3": "绿冻"}.get(uid, ""))
        monkeypatch.setattr(proactive, "append_bot_message",
                            lambda uid, text: recorded.append((uid, text)))
        bot = _FakeBot()
        stats = await proactive.broadcast_proactive(
            bot, [1, 2, 3], "灰泽满去睡了，你也早点睡吧")
        assert stats["text"] == 3
        sent = {uid: message.extract_plain_text() for uid, message in bot.sent}
        assert sent["1"] == "灰泽满去睡了，小明也早点睡吧"
        assert sent["2"] == "灰泽满去睡了，你也早点睡吧"
        assert sent["3"] == "灰泽满去睡了，绿冻也早点睡吧"
        assert dict(recorded) == sent

    async def test_voice_synthesizes_each_personalized_text_once(self, monkeypatch):
        from src.plugins.chatbot import voice

        synth, sends = [], []

        async def fake_synth(text):
            synth.append(text)
            return f"wav:{text}"

        async def fake_send_file(bot, uid, is_private, wav):
            sends.append((uid, wav))
            return True

        monkeypatch.setattr(proactive, "user_address_name",
                            lambda uid: {"1": "小明", "2": "小红"}.get(uid, ""))
        monkeypatch.setattr(voice, "synthesize_voice", fake_synth)
        monkeypatch.setattr(voice, "send_voice_file", fake_send_file)
        monkeypatch.setattr(proactive, "append_bot_message", lambda *a: None)
        bot = _FakeBot()
        stats = await proactive.broadcast_proactive(
            bot, [1, 2, 3], "你也早点睡", voice=True)
        assert stats["voice"] == 3
        assert len(synth) == 3 and len(set(synth)) == 3
        assert set(synth) == {"小明也早点睡", "小红也早点睡", "你也早点睡"}
        assert dict(sends) == {"1": "wav:小明也早点睡", "2": "wav:小红也早点睡",
                               "3": "wav:你也早点睡"}


class _StageClient:
    """判官 / 理解层 / 表达层三路分派：按 prompt 特征，不靠顺序。"""

    def __init__(self, out="明天见啦", unclear=False):
        self.calls = []
        self.out, self.unclear = out, unclear
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        prompt = kwargs["messages"][-1]["content"]
        self.calls.append(prompt)
        if "够不够撑起" in prompt:
            content = '{"enough": true}'
        elif "摘录式理解" in prompt:
            import json
            content = json.dumps({
                "type": "晚安告别", "subject": "灰泽满说明天见",
                "points": [{"text": "灰泽满说明天见", "quote": "明天见"}],
                "quotes": ["明天见"], "unknowns": [], "unclear": self.unclear,
            }, ensure_ascii=False)
        else:
            content = self.out
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(content=content), finish_reason="stop")])


class TestTwoStageCompose:
    async def test_uses_understanding_then_expression(self, monkeypatch):
        client = _StageClient(out="明天见啦")
        monkeypatch.setattr(proactive, "_get_clients", lambda: (client, object()))
        out = await compose_proactive("明天见", "B站")
        assert out == "明天见啦"
        assert isinstance(out, proactive.ProactiveText)
        assert out.draft is not None
        assert "主体：灰泽满说明天见" in out.draft.understanding
        assert len(client.calls) == 3  # 判官 + 理解 + 表达
        assert any("【粉丝的视角要点】" in c and "灰泽满说明天见" in c for c in client.calls)

    async def test_unclear_understanding_skips_expression(self, monkeypatch):
        client = _StageClient(unclear=True)
        monkeypatch.setattr(proactive, "_get_clients", lambda: (client, object()))
        assert await compose_proactive("写完了…终于写完了…", "B站") is None
        # 判官 + AUX 理解 + REPLY 复核（AUX 判 unclear 时复核一次）；表达层没调
        assert len(client.calls) == 3

    async def test_understanding_uses_aux_by_default_and_reply_when_disabled(self, monkeypatch):
        monkeypatch.setattr(proactive, "aux_clients_or", lambda fallback: ("aux_c", None))
        monkeypatch.setattr(proactive, "aux_model", lambda main: "aux_m")
        monkeypatch.setattr(proactive, "_generation_clients", lambda: ("reply_c", None))
        monkeypatch.setattr(proactive, "_generation_model", lambda: "reply_m")
        monkeypatch.setenv("PROACTIVE_UNDERSTAND_AUX", "1")
        assert proactive._understanding_clients() == ("aux_c", "aux_m")
        monkeypatch.setenv("PROACTIVE_UNDERSTAND_AUX", "0")
        assert proactive._understanding_clients() == ("reply_c", "reply_m")

    async def test_invalid_aux_understanding_falls_back_to_reply(self, monkeypatch):
        class _Client:
            def __init__(self, kind):
                self.kind = kind
                self.chat = self
                self.completions = self

            async def create(self, **kwargs):
                prompt = kwargs["messages"][-1]["content"]
                if "够不够撑起" in prompt:
                    content = '{"enough": true}'
                elif "摘录式理解" in prompt:
                    content = ("not json" if self.kind == "aux"
                               else '{"type":"生活分享","subject":"灰泽满说明天见","points":[],"quotes":[],"unknowns":[],"unclear":false}')
                else:
                    content = "明天见啦"
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=content), finish_reason="stop")])

        monkeypatch.setattr(proactive, "_get_clients", lambda: (_Client("aux"), object()))
        monkeypatch.setattr(proactive, "_generation_clients", lambda: (_Client("reply"), None))
        monkeypatch.setattr(proactive, "aux_clients_or", lambda fallback: (_Client("aux"), None))
        monkeypatch.setattr(proactive, "aux_model", lambda main: "aux_m")
        monkeypatch.setenv("PROACTIVE_UNDERSTAND_AUX", "1")
        out = await compose_proactive("明天见", "B站")
        assert out == "明天见啦"
        assert out.draft is not None and "灰泽满说明天见" in out.draft.understanding


class _FakeGenClient:
    def __init__(self, delay=0.0, fail=False):
        self.calls = 0
        self.active = 0
        self.max_active = 0
        self.delay, self.fail = delay, fail
        self.chat = self
        self.completions = self

    async def create(self, **kwargs):
        self.calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.delay:
                await asyncio.sleep(self.delay)
            if self.fail:
                raise RuntimeError("llm down")
            prompt = kwargs["messages"][-1]["content"]
            card = ""
            if "【你记得的关于这位绿冻的信息】" in prompt:
                card = prompt.split("【你记得的关于这位绿冻的信息】", 1)[1].split("\n", 2)[1].strip()
            return SimpleNamespace(choices=[SimpleNamespace(
                message=SimpleNamespace(content=f"个性化:{card}"), finish_reason="stop")])
        finally:
            self.active -= 1


class TestDraftMemoryBroadcast:
    """有 draft 时：按唯一记忆卡逐人表达，无卡用户走基线，限并发+超时回退。"""

    def _draft(self):
        return proactive.ProactiveDraft(
            content="今天发了个动态", source="B站", understanding="要点")

    def _patch_common(self, monkeypatch, client):
        monkeypatch.setattr(proactive, "_generation_clients", lambda: (client, None))
        monkeypatch.setattr(proactive, "append_bot_message", lambda *a: None)
        monkeypatch.setattr(proactive, "_record_delivery", lambda *a, **k: None)

    async def test_card_users_get_generated_text_and_cards_are_deduped(self, monkeypatch):
        cards = {"1": "称呼：小明", "2": "称呼：小明", "3": "称呼：小红"}
        monkeypatch.setattr(proactive, "user_state_card", lambda uid: cards.get(str(uid), ""))
        client = _FakeGenClient()
        self._patch_common(monkeypatch, client)
        bot = _FakeBot()
        text = proactive.ProactiveText("基线文案", self._draft())
        stats = await proactive.broadcast_proactive(bot, [1, 2, 3, 4], text)
        assert stats["text"] == 4
        sent = {uid: msg.extract_plain_text() for uid, msg in bot.sent}
        assert sent["1"] == sent["2"] == "个性化:称呼：小明"
        assert sent["3"] == "个性化:称呼：小红"
        assert sent["4"] == "基线文案"
        assert client.calls == 2, "同卡只调一次模型"

    async def test_memory_concurrency_is_bounded(self, monkeypatch):
        cards = {str(i): f"称呼：用户{i}" for i in range(1, 9)}
        monkeypatch.setattr(proactive, "user_state_card", lambda uid: cards.get(str(uid), ""))
        monkeypatch.setenv("PROACTIVE_MEMORY_CONCURRENCY", "2")
        client = _FakeGenClient(delay=0.05)
        self._patch_common(monkeypatch, client)
        bot = _FakeBot()
        await proactive.broadcast_proactive(
            bot, list(range(1, 9)), proactive.ProactiveText("基线文案", self._draft()))
        assert client.calls == 8
        assert client.max_active <= 2

    async def test_generation_failure_falls_back_to_base_text(self, monkeypatch):
        monkeypatch.setattr(proactive, "user_state_card", lambda uid: "称呼：小明")
        client = _FakeGenClient(fail=True)
        self._patch_common(monkeypatch, client)
        bot = _FakeBot()
        stats = await proactive.broadcast_proactive(
            bot, [1], proactive.ProactiveText("基线文案", self._draft()))
        assert stats["text"] == 1
        assert bot.sent[0][1].extract_plain_text() == "基线文案"

    async def test_generation_timeout_falls_back_to_base_text(self, monkeypatch):
        monkeypatch.setattr(proactive, "user_state_card", lambda uid: "称呼：小明")
        monkeypatch.setenv("PROACTIVE_MEMORY_TIMEOUT", "0.1")
        client = _FakeGenClient(delay=0.4)
        self._patch_common(monkeypatch, client)
        bot = _FakeBot()
        await proactive.broadcast_proactive(
            bot, [1], proactive.ProactiveText("基线文案", self._draft()))
        assert bot.sent[0][1].extract_plain_text() == "基线文案"

    async def test_voice_tts_is_serial_and_deduped(self, monkeypatch):
        from src.plugins.chatbot import voice

        cards = {"1": "称呼：卡甲", "2": "称呼：卡甲", "3": "称呼：卡乙"}
        monkeypatch.setattr(proactive, "user_state_card", lambda uid: cards.get(str(uid), ""))
        client = _FakeGenClient()
        self._patch_common(monkeypatch, client)
        synth, sends = [], []
        active = {"n": 0, "max": 0}

        async def fake_synth(text):
            active["n"] += 1
            active["max"] = max(active["max"], active["n"])
            await asyncio.sleep(0.01)
            synth.append(text)
            active["n"] -= 1
            return f"wav:{text}"

        async def fake_send_file(bot, uid, is_private, wav):
            sends.append((uid, wav))
            return True

        monkeypatch.setattr(voice, "synthesize_voice", fake_synth)
        monkeypatch.setattr(voice, "send_voice_file", fake_send_file)
        bot = _FakeBot()
        stats = await proactive.broadcast_proactive(
            bot, [1, 2, 3, 4], proactive.ProactiveText("基线文案", self._draft()), voice=True)
        assert stats["voice"] == 4
        assert active["max"] == 1, "TTS 必须串行"
        assert len(synth) == 3, "基线 + 两张不同卡 = 3 段唯一文案"
        wavs = dict(sends)
        assert wavs["1"] == wavs["2"] and wavs["1"] != wavs["3"]
        assert wavs["4"] == "wav:基线文案"


class TestMemoryEligibilityAndAnchors:
    def test_only_name_selfref_ritual_cards_are_eligible(self):
        assert proactive._card_eligible_for_memory("称呼：测试小甲\n地点：中国北方")
        assert proactive._card_eligible_for_memory("仪式：晚安：亲亲")
        assert proactive._card_eligible_for_memory("灰泽满在这段私聊中的自称：小满")
        assert not proactive._card_eligible_for_memory("地点：澳洲\n身份：学生")
        assert not proactive._card_eligible_for_memory("相处：用户低落时先接住情绪")

    def test_meaningful_personalization_needs_new_anchor(self):
        card = "称呼：测试小甲\n仪式：晚安/睡前：要叫用户宝宝+说晚安"
        base = "晚安晚安啦。"
        assert proactive._meaningful_personalization("测试小甲，晚安晚安啦。", base, card) is True
        assert proactive._meaningful_personalization("宝宝晚安，晚安晚安。", base, card) is True
        assert proactive._meaningful_personalization("晚安晚安，灰泽满要睡啦。", base, card) is False
        # 锚点本身就在基线里 -> 不算个性化差异
        assert proactive._meaningful_personalization("晚安晚安啦。", base, card) is False

    async def test_normal_card_skips_llm_and_uses_base(self, monkeypatch):
        monkeypatch.setattr(proactive, "user_state_card", lambda uid: "地点：澳洲")
        client = _FakeGenClient()
        monkeypatch.setattr(proactive, "_generation_clients", lambda: (client, None))
        monkeypatch.setattr(proactive, "append_bot_message", lambda *a: None)
        monkeypatch.setattr(proactive, "_record_delivery", lambda *a, **k: None)
        draft = proactive.ProactiveDraft(content="今天发了个动态", source="B站", understanding="要点")
        bot = _FakeBot()
        await proactive.broadcast_proactive(
            bot, [1], proactive.ProactiveText("基线文案", draft))
        assert client.calls == 0
        assert bot.sent[0][1].extract_plain_text() == "基线文案"

    async def test_pipeline_tts_starts_before_slow_llm_finishes(self, monkeypatch):
        from src.plugins.chatbot import voice

        cards = {"1": "称呼：快甲", "2": "称呼：慢乙"}
        monkeypatch.setattr(proactive, "user_state_card", lambda uid: cards.get(str(uid), ""))
        monkeypatch.setattr(proactive, "append_bot_message", lambda *a: None)
        monkeypatch.setattr(proactive, "_record_delivery", lambda *a, **k: None)
        released = asyncio.Event()
        fast_synth_done = asyncio.Event()

        class _Client:
            def __init__(self):
                self.chat = self
                self.completions = self

            async def create(self, **kwargs):
                prompt = kwargs["messages"][-1]["content"]
                if "称呼：慢乙" in prompt:
                    await released.wait()
                    text = "慢乙，灰泽满在做苹果糖哦。"
                else:
                    text = "快甲，灰泽满在做苹果糖哦。"
                return SimpleNamespace(choices=[SimpleNamespace(
                    message=SimpleNamespace(content=text), finish_reason="stop")])

        async def fake_synth(text):
            if "快甲" in text:
                fast_synth_done.set()
            return f"wav:{text}"

        async def fake_send_file(bot, uid, is_private, wav):
            return True

        monkeypatch.setattr(proactive, "_generation_clients", lambda: (_Client(), None))
        monkeypatch.setattr(voice, "synthesize_voice", fake_synth)
        monkeypatch.setattr(voice, "send_voice_file", fake_send_file)
        draft = proactive.ProactiveDraft(content="今天发了个动态", source="B站", understanding="要点")
        task = asyncio.create_task(proactive.broadcast_proactive(
            _FakeBot(), [1, 2], proactive.ProactiveText("基线文案", draft), voice=True))
        await asyncio.wait_for(fast_synth_done.wait(), timeout=1.0)
        assert not released.is_set(), "快卡的 TTS 应在慢卡 LLM 完成前开始"
        released.set()
        stats = await task
        assert stats["voice"] == 2
