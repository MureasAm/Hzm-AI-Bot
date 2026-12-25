"""`config.extract_chat_content`：LLM 响应的安全解析。

为什么值得单独测：以前 9 个调用点都直接写 `resp.choices[0].message.content.strip()`，
只在"响应形状永远正确"时才成立。实测踩过上游偶发返回 `choices: null`，
三个调用点**同时**报 `'NoneType' object is not subscriptable`——完全没法定位。
还有一个**静默**的坏形状：思考模式吃光 max_tokens → content 是空串、不报错，
功能悄悄失灵（记忆提取/行为分类拿到空串当"这次没结果"）。
"""
from types import SimpleNamespace
import asyncio
import json
import time

import pytest

from src.plugins.chatbot import config, constants
from src.plugins.chatbot.config import (extract_chat_content, _ClientProxy, _ChainCompletions,
                                        _mk_client)


class _Msg:
    def __init__(self, content, reasoning=None):
        self.content = content
        if reasoning is not None:
            self.reasoning_content = reasoning


class _Choice:
    def __init__(self, content, finish="stop", reasoning=None):
        self.message = _Msg(content, reasoning)
        self.finish_reason = finish


class _Resp:
    def __init__(self, choices):
        self.choices = choices


class TestExtractChatContent:
    def test_normal_content_returned_stripped(self):
        assert extract_chat_content(_Resp([_Choice("  在。  ")])) == "在。"

    def test_upstream_policy_error_text_is_rejected(self):
        text = ("The prompt could not be submitted. The prompt contains sensitive words "
                "that violate Google's [Generative AI Prohibited Use policy]"
                "(https://policies.google.com/terms/generative-ai/use-policy).")
        with pytest.raises(RuntimeError, match="上游报错"):
            extract_chat_content(_Resp([_Choice(text)]))

    @pytest.mark.parametrize(("content", "expected"), [
        ("  <thinking> </thinking>，晚安呀，早点睡。", "晚安呀，早点睡。"),
        ("<THINK>实际推理</THINK>\n正文", "正文"),
    ], ids=["empty-thinking-prefix", "uppercase-think-prefix"])
    def test_strips_bare_leading_thinking_block(self, content, expected):
        assert extract_chat_content(_Resp([_Choice(content)])) == expected

    @pytest.mark.parametrize("content", [
        "```html\n<thinking>标签示例</thinking>\n```",
        "`<think>标签示例</think>`",
        "「<thinking>标签示例</thinking>」就是这行原文。",
    ], ids=["fenced", "inline", "quoted"])
    def test_keeps_literal_thinking_tag_examples(self, content):
        assert extract_chat_content(_Resp([_Choice(content)])) == content

    @pytest.mark.parametrize("content", [
        "<thinking>只剩内部推理</thinking>",
        "<thinking>没有闭合的内部推理",
        "<thinking>错闭合的内部推理</think>\n正文",
    ], ids=["reasoning-only", "unclosed", "mismatched-close"])
    def test_unusable_thinking_prefix_raises_for_missing_body(self, content):
        with pytest.raises(RuntimeError):
            extract_chat_content(_Resp([_Choice(content)]))

    def test_choices_none_raises_readable_error(self):
        # 上游偶发返回 choices: null —— 报错必须说人话，而不是 'NoneType' object is not subscriptable
        with pytest.raises(RuntimeError) as e:
            extract_chat_content(_Resp(None))
        assert "choices" in str(e.value)

    def test_choices_empty_list_raises(self):
        with pytest.raises(RuntimeError):
            extract_chat_content(_Resp([]))

    def test_content_none_raises(self):
        with pytest.raises(RuntimeError) as e:
            extract_chat_content(_Resp([_Choice(None)]))
        assert "content 为 None" in str(e.value)

    def test_empty_content_raises_with_thinking_hint(self):
        # 思考模式吃光 max_tokens 的典型形状：content=""、finish_reason=length、有 reasoning
        with pytest.raises(RuntimeError) as e:
            extract_chat_content(_Resp([_Choice("", finish="length", reasoning="想了很多" * 5)]))
        msg = str(e.value)
        assert "正文为空" in msg and "max_tokens" in msg

    def test_missing_message_attr_raises(self):
        class _Bare:
            choices = [object()]      # 没有 .message

        with pytest.raises(RuntimeError):
            extract_chat_content(_Bare())

    def test_missing_choices_attr_raises(self):
        with pytest.raises(RuntimeError):
            extract_chat_content(object())   # 完全没有 choices 属性

    def test_whitespace_only_content_raises(self):
        with pytest.raises(RuntimeError):
            extract_chat_content(_Resp([_Choice("   \n  ")]))


def _ok(text):
    """一个形状正常的假响应。"""
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def _text(resp):
    """从假响应里取正文——链现在返回的是**响应对象**，不是字符串。"""
    return resp.choices[0].message.content


class TestModelFallbackChain:
    """按顺序自动降级：**gemini → luna → deepseek**（2026-10-14）。

    起因：中转站的 gemini 线路整条 500 挂了 75 分钟，而 bot 只会一轮一轮地回兜底文案。
    端点/模型级故障是运维问题，不该表现成"她不在"。
    """

    @staticmethod
    def _client(result=None, error=None, calls=None):
        """一个长得像 AsyncOpenAI 的假客户端；`result` 传字符串会自动包成正常形状的响应。"""
        async def create(**kw):
            if calls is not None:
                calls.append(kw)
            if error is not None:
                raise error
            return _ok(result) if isinstance(result, str) else result
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    def _chain(self, *specs, cooldown=60):
        """specs: (model, result, error[, calls])——按顺序当作第 1/2/3/… 层。"""
        layers = []
        for spec in specs:
            model, result, error = spec[0], spec[1], spec[2]
            calls = spec[3] if len(spec) > 3 else None
            layers.append((TestModelFallbackChain._client(result, error, calls), model, model))
        return _ChainCompletions(layers, cooldown=cooldown)

    async def test_primary_ok_stops_at_first_layer(self):
        second = []
        chain = self._chain(("m1", "主的", None), ("m2", "二层的", None, second))
        assert _text(await chain.create(model="m1", messages=[])) == "主的"
        assert second == [], "第 1 层正常时不该动后面的"

    async def test_falls_through_in_order(self):
        second, third = [], []
        chain = self._chain(("m1", None, RuntimeError("500")),
                            ("m2", "二层的", None, second),
                            ("m3", "三层的", None, third))
        assert _text(await chain.create(model="m1", messages=[])) == "二层的"
        assert second[0]["model"] == "m2", "降级时要把 model 换成那一层的"
        assert third == []

    async def test_skips_to_third_when_second_also_down(self):
        chain = self._chain(("m1", None, RuntimeError("一层挂")),
                            ("m2", None, RuntimeError("二层挂")),
                            ("m3", "三层的", None))
        assert _text(await chain.create(model="m1", messages=[])) == "三层的"

    async def test_all_down_reraises_last_error(self):
        chain = self._chain(("m1", None, RuntimeError("一层挂")), ("m2", None, RuntimeError("二层挂")))
        with pytest.raises(RuntimeError, match="二层挂"):
            await chain.create(model="m1", messages=[])

    # ---- 形状坏也要往下走（2026-10-14 真实撞到）----

    async def test_no_choices_falls_through(self):
        """上游偶发返回 `choices` 为空的"200 响应"——HTTP 成功不等于能用的响应。

        链以前只认异常、把它当成功返回，下游 `extract_chat_content` 才发现形状不对，
        **那时已经在链外，不会再降级** → 整轮掉进"小满现在不在哦~"。
        """
        second = []
        chain = self._chain(("m1", SimpleNamespace(choices=None), None), ("m2", "二层的", None, second))
        assert _text(await chain.create(model="m1", messages=[])) == "二层的"
        assert second, "形状不对就该试下一层"

    async def test_empty_body_falls_through(self):
        empty = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="  "))])
        chain = self._chain(("m1", empty, None), ("m2", "二层的", None))
        assert _text(await chain.create(model="m1", messages=[])) == "二层的"

    async def test_unclosed_thinking_prefix_falls_through_to_next_layer(self):
        second = []
        chain = self._chain(("m1", "<thinking>缺失闭合的内部推理", None),
                            ("m2", "下一层正常正文。", None, second))

        assert extract_chat_content(await chain.create(model="m1", messages=[])) == "下一层正常正文。"
        assert second and second[0]["model"] == "m2"

    async def test_bad_shape_on_last_layer_is_returned_as_is(self):
        """最后一层也坏 → 原样返回，让调用方照旧报错（保留那句能看懂的日志）。"""
        bad = SimpleNamespace(choices=[])
        chain = self._chain(("m1", "好的", None), ("m2", bad, None))
        chain._down_until[0] = time.monotonic() + 60      # 逼它直接走最后一层
        assert await chain.create(model="m1", messages=[]) is bad

    # ---- 切换的粘性 ----

    async def test_failed_layer_stays_until_threshold(self, monkeypatch):
        """一次失败不再全网切走：连续 3 次失败才打开这一层（2026-11-13 用户定）。

        每次失败本轮仍然降级（保证有回复），但后续调用继续先试这一层。
        """
        monkeypatch.setattr(config, "_CHAIN_RETRY_SEC", 600.0)
        first = []
        chain = _ChainCompletions([
            (TestModelFallbackChain._client(None, RuntimeError("500"), first), "m1", "m1"),
            (TestModelFallbackChain._client("二层的", calls=None), "m2", "m2"),
        ])
        await chain.create(model="m1", messages=[])
        n = len(first)
        await chain.create(model="m1", messages=[])
        assert len(first) == n + 1, "第二次调用仍该先试原层"
        assert 0 not in chain._down_until, "两次失败还不够，不该下线"
        await chain.create(model="m1", messages=[])
        assert 0 in chain._down_until, "连续第三次失败才打开"
        n = len(first)
        await chain.create(model="m1", messages=[])
        assert len(first) == n, "打开后窗口内不再撞它"

    async def test_default_layer_does_not_stick_forever(self, monkeypatch):
        """**但它必须会自己回来**（用户 2026-10-14 第二轮，当天就发现的问题）。

        中间那版是"永不回头"（`_down_until = inf`），用户当天的原话：
        "一旦滑到下一级模型，每次接受新消息都是以下一级模型进行回复了……一直在用 deepseek"。
        ——而**最贵的恰恰就是最后一层**（deepseek 官方按 token 计费，中转站是包月）。
        所以默认是 10 分钟回头探一次；探一次的代价只有 ~1s（`max_retries=0`）。
        """
        monkeypatch.setattr(config, "_CHAIN_RETRY_SEC", 600.0)
        chain = _ChainCompletions([
            (TestModelFallbackChain._client(None, RuntimeError("500")), "m1", "m1"),
            (TestModelFallbackChain._client("二层的"), "m2", "m2"),
        ])
        for _ in range(3):
            await chain.create(model="m1", messages=[])
        left = chain._down_until[0] - time.monotonic()
        assert left != float("inf"), "不能是「永远不回头」"
        assert 0 < left <= 601, f"该是 10 分钟量级的回头窗口，实际 {left:.0f}s"

    async def test_flaky_layer_gets_a_short_window(self, monkeypatch):
        """形状坏 = "抖了一下"，不是"挂了"：窗口短得多（默认 60s vs 600s）。

        这一层多半是好的（实测中转站 luna 6 次里 1 次卡死/空响应、其余毫秒级正常），
        用长窗口会让它白白离场十分钟，白花最后一层的钱；而它重试一次可能要等到超时（贵），
        所以也别短到"下一句就撞"。两档取值与理由见 `config._CHAIN_RETRY_SEC` 那段注释。
        """
        monkeypatch.setattr(config, "_CHAIN_RETRY_SEC", 600.0)
        monkeypatch.setattr(config, "_CHAIN_FLAKY_SEC", 60.0)
        chain = _ChainCompletions([(TestModelFallbackChain._client(SimpleNamespace(choices=None)), "m1", "m1"),
                                   (TestModelFallbackChain._client("二层的"), "m2", "m2")])
        for _ in range(2):
            await chain.create(model="m1", messages=[])
        left = chain._down_until[0] - time.monotonic()
        assert 0 < left <= 61, f"坏形状连续 2 次该用短窗口，实际 {left:.0f}s"

    async def test_recovering_layer_is_announced(self, capsys):
        """**回升**也要报一句——不然"回到 gemini 了"在日志里看不出来（降级是黑箱）。"""
        chain = self._chain(("m1", "主的", None), ("m2", "二层的", None), cooldown=600)
        await chain.create(model="m1", messages=[])
        chain._down_until[0] = time.monotonic() + 600       # 逼它降到第 2 层
        await chain.create(model="m1", messages=[])
        chain._down_until.clear()                           # 第 1 层活了
        await chain.create(model="m1", messages=[])
        out = capsys.readouterr().out
        assert "降级到第 2 层" in out and "回到第 1 层：m1" in out

    async def test_retry_sec_makes_it_come_back(self, monkeypatch):
        """设了 `LLM_CHAIN_RETRY_SEC` 就变成"过一阵回头探一次"。"""
        monkeypatch.setattr(config, "_CHAIN_RETRY_SEC", 900.0)
        chain = _ChainCompletions([(TestModelFallbackChain._client("主的"), "m1", "m1"),
                                   (TestModelFallbackChain._client("二层的"), "m2", "m2")])
        chain._down_until[0] = time.monotonic() - 1        # 已经过了回头间隔
        assert _text(await chain.create(model="m1", messages=[])) == "主的"

    # ---- 冷却 ----

    async def test_failed_layer_is_skipped_while_cooling(self):
        """挂过的那层要冷却——否则主线路挂着时，**每次调用**都先白等它 2.3~3.4 秒。"""
        first = []
        chain = self._chain(("m1", "主的", None, first), ("m2", "二层的", None))
        chain._down_until[0] = time.monotonic() + 60
        assert _text(await chain.create(model="m1", messages=[])) == "二层的"
        assert first == [], "冷却期内不该再去试它"

    async def test_recovery_clears_cooldown(self):
        """冷却到点会再试主模型；成功就把冷却清掉（恢复了要自己回来）。"""
        chain = self._chain(("m1", "主的", None), ("m2", None, RuntimeError("二层")))
        chain._down_until[0] = time.monotonic() - 1        # 冷却已过
        assert _text(await chain.create(model="m1", messages=[])) == "主的"
        assert 0 not in chain._down_until, "主模型活了就该把它的冷却清掉"

    async def test_everything_cooling_still_tries_last_layer(self):
        chain = self._chain(("m1", None, RuntimeError("一")), ("m2", None, RuntimeError("二")),
                            ("m3", "三层的", None))
        chain._down_until.update({0: time.monotonic() + 60, 1: time.monotonic() + 60})
        assert _text(await chain.create(model="m1", messages=[])) == "三层的"

    async def test_all_cooling_probes_earliest_not_only_last(self):
        """三层一起被标 down 后不能只盯最后一层：先探冷却最早到期的（可能已恢复）。

        2026-11-09 实测：全挂只试最后一层会锁死——中间层恢复了也不会被试，
        所有请求持续打最后一层，把它的网络抖动放大成"没有下一层了"。
        """
        chain = self._chain(("m1", "一层的", None), ("m2", None, RuntimeError("二")),
                            ("m3", None, RuntimeError("三")))
        now = time.monotonic()
        chain._down_until.update({0: now + 10, 1: now + 60, 2: now + 180})
        assert _text(await chain.create(model="m1", messages=[])) == "一层的"
        assert 0 not in chain._down_until, "探通了就该回到这一层"

    async def test_all_cooling_single_flight_probe(self):
        """全挂时同一层只放一个探测请求；并发会自然分散到下一层。"""
        one, two, three = [], [], []

        def _slow(name, calls):
            async def create(**kw):
                calls.append(kw)
                await asyncio.sleep(0.02)      # 让三个请求真正同时在途
                raise RuntimeError(name)
            return SimpleNamespace(chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)))

        chain = _ChainCompletions([(_slow("一", one), "m1", "m1"),
                                   (_slow("二", two), "m2", "m2"),
                                   (_slow("三", three), "m3", "m3")])
        now = time.monotonic()
        chain._down_until.update({0: now + 10, 1: now + 20, 2: now + 30})
        await asyncio.gather(*[chain.create(model="m1", messages=[]) for _ in range(3)],
                             return_exceptions=True)
        assert (len(one), len(two), len(three)) == (1, 1, 1)

    def test_all_cooling_pick_skips_layers_already_being_probed(self):
        chain = self._chain(("m1", None, RuntimeError("一")), ("m2", None, RuntimeError("二")),
                            ("m3", None, RuntimeError("三")))
        now = time.monotonic()
        chain._down_until.update({0: now + 10, 1: now + 20, 2: now + 30})
        assert chain._pick()[0][0] == 0
        chain._probing.add(0)
        assert chain._pick()[0][0] == 1
        chain._probing.add(1)
        assert chain._pick()[0][0] == 2

    # ---- 429 是"慢一点"，不是"坏了"（2026-10-14）----

    @staticmethod
    def _rate_limited():
        import httpx
        from openai import RateLimitError
        return RateLimitError("429", response=httpx.Response(
            429, request=httpx.Request("POST", "https://example.invalid/v1/chat/completions")), body=None)

    async def test_rate_limit_uses_the_short_window(self, monkeypatch):
        """429 用**软失败**的短窗口，不是"线路挂了"的长窗口。

        实测（2026-10-14）：中转站 luna 连发 5 次后额度桶就空了，之后每个 429 都在 0.2s 内被拒。
        它表达的是"你问太快了"，不是"我坏了"——用 600s 的长窗口等于把一次限流
        当成线路报废，一小时里撞上两次这层就没了。
        """
        monkeypatch.setattr(config, "_CHAIN_RETRY_SEC", 600.0)
        monkeypatch.setattr(config, "_CHAIN_FLAKY_SEC", 60.0)
        chain = _ChainCompletions([(TestModelFallbackChain._client(None, self._rate_limited()), "m1", "m1"),
                                   (TestModelFallbackChain._client("二层的"), "m2", "m2")])
        for _ in range(3):
            await chain.create(model="m1", messages=[])
        left = chain._down_until[0] - time.monotonic()
        assert 0 < left <= 61, f"429 连续 3 次该用短窗口，实际 {left:.0f}s"

    async def test_rate_limit_is_logged_as_throttling(self, capsys):
        """"限流"和"报错"在日志上要分得开——不然会被当成线路挂了。"""
        chain = _ChainCompletions([(TestModelFallbackChain._client(None, self._rate_limited()), "m1", "m1"),
                                   (TestModelFallbackChain._client("二层的"), "m2", "m2")])
        await chain.create(model="m1", messages=[])
        assert "限流（慢一点，不是坏了）" in capsys.readouterr().out

    # ---- 按层给参数（不同模型"关思考"的写法不一样）----

    async def test_layer_extra_params_are_merged(self):
        """某一层可以自带参数覆盖（`constants.MODEL_EXTRA_PARAMS`）。

        实测（2026-10-14）：中转站的 `deepseek-v4.1-flash` **不认** `thinking=disabled`——
        它会照样思考，而且**思考计入 max_tokens**：主回复额度 150 被烧光 → 正文永远是空串
        (`finish_reason=length`)，整层看起来像坏的。它认的是 `budget_tokens=0`。
        """
        calls = []
        chain = _ChainCompletions([
            (TestModelFallbackChain._client(None, RuntimeError("主层挂")), "m1", "m1", None),
            (TestModelFallbackChain._client("二层的", calls=calls), "m2", "m2",
             {"thinking": {"type": "enabled", "budget_tokens": 0}}),
        ])
        await chain.create(model="m1", messages=[], extra_body={"thinking": {"type": "disabled"}})
        assert calls[0]["extra_body"] == {"thinking": {"type": "enabled", "budget_tokens": 0}}

    async def test_layers_without_override_keep_the_callers_params(self):
        """没有覆盖的层**不许动**调用方的参数——覆盖是"某一层特例"，不是全局换写法。"""
        calls = []
        chain = _ChainCompletions([(TestModelFallbackChain._client("主的", calls=calls), None, "主", None)], cooldown=600)
        await chain.create(model="m1", messages=[], extra_body={"thinking": {"type": "disabled"}})
        assert calls[0]["extra_body"] == {"thinking": {"type": "disabled"}}

    def test_three_tuple_layers_are_tolerated(self):
        """老写法的三元组层照样收（`extra_params` 补 None）——测试和"没特例"的层都这么写。"""
        assert _ChainCompletions([("a", "b", "c")])._layers == [("a", "b", "c", None)]

    # ---- 参数传递 ----

    async def test_first_layer_keeps_callers_model_name(self):
        """第 1 层用 `model=None` 表示"用调用方传的那个"——**不能覆盖成 None**。

        踩坑（2026-10-14 当场撞到）：写成 `{**kwargs, "model": model}` 会把模型名覆盖成 None，
        上游收到 `model=null` 就报 400，而那条错误会被当成"主模型挂了"、白白降级。
        """
        first = []
        chain = _ChainCompletions([(TestModelFallbackChain._client("主的", calls=first), None, "主层")], cooldown=60)
        await chain.create(model="真模型名", messages=[])
        assert first[0]["model"] == "真模型名"

    def test_cooldown_can_be_disabled(self):
        assert _ChainCompletions([("x",) * 3], cooldown=0)._cooldown == 0

    def test_chained_clients_disable_sdk_retries(self):
        """`max_retries=0` + 显式 timeout：SDK 那两个默认值是**降级链的隐形税**。

        - 自带重试 2 次 = 每次撞死线路白等 2.6s（实测同一条线路 3.7s → 2.0s → 1.1s）——
          我们的链本身就是重试机制，再让 SDK 重试一遍只是把延迟乘三。
        - timeout 默认 600s = 上游卡住不返回时，这一轮干等十分钟才轮到降级。
        """
        cli = _mk_client("k", "https://example.invalid/v1")
        assert cli.max_retries == 0
        assert float(cli.timeout) == float(constants.LLM_TIMEOUT_SEC)

    def test_other_attributes_pass_through(self):
        """只拦 chat.completions；别的属性（embeddings 之类）要原样透传。"""
        proxy = _ClientProxy(SimpleNamespace(embeddings="原样的", chat=SimpleNamespace(
            completions=SimpleNamespace(create=None))), None)
        assert proxy.embeddings == "原样的"


class TestChainLayerBuilding:
    """链怎么从配置拼出来——**三个不同端点**（2026-10-15 起，linkapi → krill → deepseek 官方）。"""

    @staticmethod
    def _cfg(**kw):
        base = dict(openai_api_key="k1", openai_api_base="https://linkapi.ai/v1",
                    openai_model="gemini-3.1-flash-lite", llm_fallback_models="",
                    fallback_api_key="k2", fallback_api_base="https://api-slb.krill-code.net/codex/v1",
                    fallback_model="gemini-3.8-flash",
                    fallback2_api_key="k3", fallback2_api_base="https://api.deepseek.com/v1",
                    fallback2_model="deepseek-flash")
        base.update(kw)
        return SimpleNamespace(**base)

    def test_endpoints_come_out_in_order(self):
        eps = config._more_endpoints(self._cfg())
        assert [e[2] for e in eps] == ["gemini-3.8-flash", "deepseek-flash"]
        assert eps[0][1] == "https://api-slb.krill-code.net/codex/v1"

    def test_aux_prefix_reads_aux_endpoints(self):
        """辅助链读 `AUX_*` 那一套，和主链互不干扰（2026-10-30 双链）。"""
        cfg = self._cfg(aux_api_key="a1", aux_api_base="https://www.traxnode.com/v1",
                        aux_model="gemini-2.5-flash-lite",
                        aux_fallback1_api_key="a2", aux_fallback1_api_base="https://u-ai.me/v1",
                        aux_fallback1_model="gemini-3.1-flash-lite")
        layers = config._chain_layers(cfg, prefix="aux_")
        assert layers[0][2] == "gemini-2.5-flash-lite（www.traxnode.com）"
        assert [l[2] for l in layers[1:]] == ["gemini-3.1-flash-lite（u-ai.me）"]

    def test_vision_defaults_to_aux_endpoint(self, monkeypatch):
        """视觉默认跟**辅助链**端点，不再跟主端点。

        踩坑（2026-10-30）：主链换成 apigoto 后视觉跟着搬过去，而 apigoto 没有
        `gemini-3.1-flash-lite` → 每次看图 404「不支持此模型」。视觉是 gemini 的活，
        天然属于辅助链那一侧。
        """
        cfg = SimpleNamespace(vision_model="gemini-2.5-flash-lite",
                              aux_api_key="a1", aux_api_base="https://www.traxnode.com/v1",
                              openai_api_key="k1", openai_api_base="https://api.apigoto.com/v1",
                              zhipu_api_key="z")
        monkeypatch.setattr(config, "get_driver", lambda: SimpleNamespace(config=cfg))
        monkeypatch.setattr(config, "_vision_client_cache", None)
        monkeypatch.setenv("AUX_CHAIN", "1")
        client = config.get_vision_client()
        assert "traxnode" in str(client.base_url)
        assert client.max_retries == 2, "视觉不走链，必须靠 SDK 自己重试连接抖动"

    def test_unnumbered_fallback_still_works(self):
        """不带编号的 `FALLBACK_*` 仍当第 1 个端点读——**老配置不该因为这次改动失效**。"""
        cfg = self._cfg(fallback2_api_key=None, fallback2_api_base=None, fallback2_model=None)
        eps = config._more_endpoints(cfg)
        assert [e[2] for e in eps] == ["gemini-3.8-flash"]
        assert config._more_endpoints(self._cfg(fallback_api_key=None,
                                                fallback_api_base=None,
                                                fallback_model=None))[0][2] == "deepseek-flash"

    def test_fallback1_key_wins_over_unnumbered(self):
        eps = config._more_endpoints(self._cfg(fallback1_api_key="k1b", fallback1_model="第1个"))
        assert [e[2] for e in eps] == ["第1个", "deepseek-flash"]

    def test_layers_carry_their_own_params(self):
        """每层的参数覆盖按**它自己的模型名**取（两个 gemini 层都要 thinking_level=low）。"""
        layers = config._chain_layers(self._cfg())
        assert [l[2].split("（")[0] for l in layers] == \
            ["gemini-3.1-flash-lite", "gemini-3.8-flash", "deepseek-flash"]
        assert layers[0][3] == {"generation_config": {"thinking_level": "low"}}
        assert layers[1][3] == {"generation_config": {"thinking_level": "low"}}
        assert layers[2][3] is None


class TestNativeReplyChain:
    def test_uai_native_is_scoped_to_reply_primary(self):
        from src.plugins.chatbot.gemini_native import GeminiNativeClient

        profile = SimpleNamespace(
            reply_api_base="https://u-ai.me/v1beta",
            reply_api_key="reply-key",
            reply_model="gemini-3.1-flash-lite",
            reply_fallback1_api_base="https://s3.ink/v1",
            reply_fallback1_api_key="fallback-key",
            reply_fallback1_model="deepseek-v4.1-flash",
            aux_api_base="https://u-ai.me/v1",
            aux_api_key="aux-key",
            aux_model="gemini-3.1-flash-lite",
        )
        first, fallback = config._chain_layers(profile, prefix="reply_")
        assert isinstance(first[0], GeminiNativeClient)
        assert first[2] == "gemini-3.1-flash-lite（u-ai.me）"
        assert str(fallback[0].base_url).rstrip("/") == "https://s3.ink/v1"
        assert fallback[1] == "deepseek-v4.1-flash"
        (aux,) = config._chain_layers(profile, prefix="aux_")
        assert not isinstance(aux[0], GeminiNativeClient)


class TestServedByIsVisible:
    """三个端点之后，**日志和账本必须看得出这轮是哪个站答的**（2026-10-15）。

    起因：链变成 linkapi → krill → deepseek 官方之后，两个站可能挂着**同名不同价**的模型，
    光看模型名分不出来。第 1 层的标签原来还**只有模型名**（别的层都带端点），更看不出来。
    """

    def test_primary_layer_label_carries_the_host(self):
        layers = config._chain_layers(TestChainLayerBuilding._cfg())
        assert layers[0][2] == "gemini-3.1-flash-lite（linkapi.ai）", \
            "第 1 层也得带端点名，否则日志上分不出是哪个站"

    async def test_served_by_is_stamped_and_printed(self, capsys, monkeypatch):
        monkeypatch.setattr(config, "_SERVED_BY", config.contextvars.ContextVar("t", default=""))
        chain = _ChainCompletions([(TestModelFallbackChain._client("主的"), "m1", "m1（某站）", None)])
        resp = await chain.create(model="m1", messages=[])
        assert config._SERVED_BY.get() == "m1（某站）"
        config.log_cache_usage(
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="x"))],
                            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1), model="m1"),
            "主回复")
        assert "[m1（某站）]" in capsys.readouterr().out, "日志要打层标签、不是光打模型名"

    async def test_ledger_row_records_the_layer(self, tmp_path, monkeypatch):
        """账本多一列 `layer`——**按模型定价时，同名不同价的两个站得靠它分**。"""
        monkeypatch.setattr(config, "USAGE_LOG_FILE", tmp_path / "u.jsonl")
        monkeypatch.delenv("LLM_USAGE", raising=False)
        monkeypatch.setattr(config, "_SERVED_BY", config.contextvars.ContextVar("t2", default=""))
        chain = _ChainCompletions([(TestModelFallbackChain._client("主的"), "m1", "m1（某站）", None)])
        resp = await chain.create(model="m1", messages=[])
        resp.usage = SimpleNamespace(prompt_tokens=10, completion_tokens=1)
        config.log_cache_usage(resp, "主回复")
        rec = json.loads((tmp_path / "u.jsonl").read_text(encoding="utf-8").strip())
        assert rec["layer"] == "m1（某站）"


class TestTransientFailures:
    """**"抖一下"和"真挂了"要分开**（2026-10-15 用户反馈两件事后加的）。

    用户原话：① "link 的 gemini 调用失败之后十多分钟都是下一层，是不是太长了"；
    ② "我这其中转站没收到调用失败的日志，但代码后台显示 APIConnectionError"。
    ——两条指向同一个毛病：**分类太粗**。
    """

    @staticmethod
    def _conn_err():
        import httpx
        from openai import APIConnectionError
        return APIConnectionError(request=httpx.Request("POST", "https://example.invalid/v1"))

    async def test_connection_error_uses_the_short_window(self, monkeypatch):
        """**连不上 = 网络层的事，请求可能根本没到站**——不能因此把渠道锁十分钟。

        `APIConnectionError` 说明的是"我们和它之间没接上"，**对那条渠道好不好一无所知**；
        而中转站那边也不会有记录（用户实测：中转站没日志、代码里有报错——**两边对得上**）。
        """
        monkeypatch.setattr(config, "_CHAIN_RETRY_SEC", 180.0)
        monkeypatch.setattr(config, "_CHAIN_FLAKY_SEC", 60.0)
        chain = _ChainCompletions([(TestModelFallbackChain._client(None, self._conn_err()), "m1", "m1"),
                                   (TestModelFallbackChain._client("二层的"), "m2", "m2")])
        for _ in range(3):
            await chain.create(model="m1", messages=[])
        left = chain._down_until[0] - time.monotonic()
        assert 0 < left <= 61, f"连不上连续 3 次该用短窗口，实际 {left:.0f}s"

    async def test_connection_error_is_logged_as_network(self, capsys):
        """日志要写出"这是网络层"，不然会被当成渠道坏了。"""
        chain = _ChainCompletions([(TestModelFallbackChain._client(None, self._conn_err()), "m1", "m1"),
                                   (TestModelFallbackChain._client("二层的"), "m2", "m2")])
        await chain.create(model="m1", messages=[])
        out = capsys.readouterr().out
        assert "连不上（网络层，不是它坏了）" in out

    async def test_server_error_still_uses_the_long_window(self, monkeypatch):
        """真 5xx 还是用长窗口——那种确实说明上游有问题。"""
        monkeypatch.setattr(config, "_CHAIN_RETRY_SEC", 180.0)
        monkeypatch.setattr(config, "_CHAIN_FLAKY_SEC", 60.0)
        chain = _ChainCompletions([(TestModelFallbackChain._client(None, RuntimeError("500")), "m1", "m1"),
                                   (TestModelFallbackChain._client("二层的"), "m2", "m2")])
        for _ in range(3):
            await chain.create(model="m1", messages=[])
        left = chain._down_until[0] - time.monotonic()
        assert 60 < left <= 181, f"5xx 连续 3 次该用长窗口，实际 {left:.0f}s"

    def test_default_retry_window_is_five_minutes(self):
        """默认 300 秒（2026-11-14 用户定：主回复链失败后要等更久再探回来）。"""
        assert config._CHAIN_RETRY_SEC == 300.0


    # ---- 2026-11-13：失败阈值 / 永久错误 / 超时 / 半开 ----

    async def test_permanent_error_opens_immediately(self, monkeypatch):
        import httpx
        from openai import AuthenticationError
        monkeypatch.setattr(config, "_CHAIN_PERMANENT_SEC", 600.0)
        err = AuthenticationError("401", response=httpx.Response(
            401, request=httpx.Request("POST", "https://example.invalid")), body=None)
        calls = []
        chain = _ChainCompletions([
            (TestModelFallbackChain._client(None, err, calls), "m1", "m1"),
            (TestModelFallbackChain._client("二层的"), "m2", "m2"),
        ])
        await chain.create(model="m1", messages=[])
        left = chain._down_until[0] - time.monotonic()
        assert 0 < left <= 601, f"401 该立即打开，实际 {left:.0f}s"

    async def test_timeout_opens_after_two(self, monkeypatch):
        import httpx
        from openai import APITimeoutError
        monkeypatch.setattr(config, "_CHAIN_FLAKY_SEC", 60.0)
        err = APITimeoutError(request=httpx.Request("POST", "https://example.invalid"))
        calls = []
        chain = _ChainCompletions([
            (TestModelFallbackChain._client(None, err, calls), "m1", "m1"),
            (TestModelFallbackChain._client("二层的"), "m2", "m2"),
        ])
        await chain.create(model="m1", messages=[])
        assert 0 not in chain._down_until, "一次超时先别下线"
        await chain.create(model="m1", messages=[])
        left = chain._down_until[0] - time.monotonic()
        assert 0 < left <= 61, f"连续两次超时才打开，实际 {left:.0f}s"

    async def test_success_resets_consecutive_failures(self, monkeypatch):
        monkeypatch.setattr(config, "_CHAIN_RETRY_SEC", 600.0)
        seq = [False, False, True, False]
        state = {"i": 0}

        async def create(**kw):
            ok = seq[state["i"]]
            state["i"] += 1
            if not ok:
                raise RuntimeError("500")
            return _ok("成功")

        client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=create)))
        chain = _ChainCompletions([(client, "m1", "m1")])
        with pytest.raises(RuntimeError):
            await chain.create(model="m1", messages=[])
        with pytest.raises(RuntimeError):
            await chain.create(model="m1", messages=[])
        assert 0 not in chain._down_until, "两次失败还不够"
        assert _text(await chain.create(model="m1", messages=[])) == "成功"
        assert chain._consecutive.get(0, 0) == 0, "成功要清空连续失败"
        with pytest.raises(RuntimeError):
            await chain.create(model="m1", messages=[])
        assert 0 not in chain._down_until, "成功之后重新计数，不该秒开"

    async def test_five_failures_in_window_open_despite_successes(self, monkeypatch):
        """失败率规则：5 次失败 / 60 秒（尝试 ≥5 次、失败率 ≥50%）也会打开。"""
        monkeypatch.setattr(config, "_CHAIN_RETRY_SEC", 600.0)
        seq = [False, True, False, True, False, True, False, True, False]
        state = {"i": 0}

        async def create(**kw):
            ok = seq[state["i"]]
            state["i"] += 1
            if not ok:
                raise RuntimeError("500")
            return _ok("成功")

        client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=create)))
        chain = _ChainCompletions([(client, "m1", "m1")])
        for _ in seq:
            try:
                await chain.create(model="m1", messages=[])
            except RuntimeError:
                pass
        assert 0 in chain._down_until, "5 次失败/9 次尝试应触发失败率阈值"

    async def test_half_open_probe_is_single_flight(self):
        """冷却结束后只放一个探测请求，其他并发请求走下一层。"""
        first = []
        second = []

        async def make(name, calls, ok):
            async def create(**kw):
                calls.append(kw)
                await asyncio.sleep(0.02)
                if ok:
                    return _ok("二层的")
                raise RuntimeError(name)
            return SimpleNamespace(chat=SimpleNamespace(
                completions=SimpleNamespace(create=create)))

        c0 = await make("一", first, False)
        c1 = await make("二", second, True)
        chain = _ChainCompletions([(c0, "m1", "m1"), (c1, "m2", "m2")])
        chain._open(0, 60)                # 已打开
        chain._down_until[0] = time.monotonic() - 1   # 冷却已过，等待半开
        await asyncio.gather(chain.create(model="m1", messages=[]),
                             chain.create(model="m1", messages=[]),
                             return_exceptions=True)
        assert len(first) == 1, "半开探测只能有一个请求撞过去"


class TestProxyRefresh:
    """VPN 本地代理端口会漂移；变了必须重建客户端，否则链永久指向死端口（2026-11-17）。"""

    def test_proxy_change_invalidates_client_caches(self, monkeypatch):
        import urllib.request
        from src.plugins.chatbot import config

        monkeypatch.setattr(config, "_proxy_fingerprint_seen", "http=http://127.0.0.1:1")
        monkeypatch.setattr(config, "_clients_cache", object())
        monkeypatch.setattr(config, "_aux_clients_cache", object())
        monkeypatch.setattr(config, "_reply_clients_cache", object())
        monkeypatch.setattr(config, "_vision_client_cache", object())
        monkeypatch.setattr(urllib.request, "getproxies",
                            lambda: {"https": "http://127.0.0.1:2"})

        assert config._invalidate_clients_if_proxy_changed() is True
        assert config._clients_cache is None
        assert config._aux_clients_cache is None
        assert config._reply_clients_cache is None
        assert config._vision_client_cache is None
        # 同一个代理指纹不重复重建
        assert config._invalidate_clients_if_proxy_changed() is False


def test_aux_pool_shuffles_each_request_and_excludes_legacy_endpoints(monkeypatch):
    calls = []
    settings = SimpleNamespace(aux_model_pool="a, b,a", aux_api_key="fake",
                               aux_api_base="https://example.invalid", zhipu_api_key="fake",
                               aux_fallback1_model="paid")

    async def create(model):
        calls.append(model)
        if model == "b":
            raise asyncio.TimeoutError()
        return _Resp([_Choice("ok")])

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(config, "_aux_clients_cache", None)
    monkeypatch.setattr(config, "get_driver", lambda: SimpleNamespace(config=settings))
    monkeypatch.setattr(config, "aux_enabled", lambda: True)
    monkeypatch.setattr(config, "_mk_client", lambda *args: fake)
    orders = iter([True, False])
    monkeypatch.setattr(config.random, "shuffle", lambda xs: xs.reverse() if next(orders) else None)
    client, _ = config.aux_clients_or(lambda: pytest.fail("unexpected fallback"))
    assert len(client.chat.completions._layers) == 2
    for _ in range(2):
        assert extract_chat_content(asyncio.run(client.chat.completions.create(model="paid"))) == "ok"
    assert calls == ["b", "a", "a"]


# ==================== 辅助模型池：池内全部试完 → 备用端点（2026-12-13） ====================
# 旧实现：单模型 8s、整池 24s。三个慢模型各吃 8s 后预算就满了，第 4 个（实测只有
# agnes 能在 8s 内答）根本没被调用；且 8s 掐断会被当成线路故障，两轮就下线 180s。
# 新实现：池内按剩余预算均分（总 30s，保证每个模型都被试到）、健康度优先、
# 我们自己掐断的超时不下线、池全挂后立刻切 AUX_FALLBACK1/2（独立 30s）。

def _pool_settings(**overrides):
    base = dict(aux_model_pool="a,b", aux_api_key="fake",
                aux_api_base="https://example.invalid/v1", zhipu_api_key="fake")
    base.update(overrides)
    return SimpleNamespace(**base)


def _model_fake(routes, calls):
    """按 `model` 名返回不同结果；值是异常就抛，是字符串就包成正常响应。"""
    async def create(**kwargs):
        model = kwargs.get("model")
        calls.append(model)
        outcome = routes.get(model)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome if isinstance(outcome, _Resp) else _ok(outcome)
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def test_aux_fallback_pool_shares_second_tier_before_deepseek(monkeypatch):
    settings = _pool_settings(
        aux_model_pool="a,b", aux_fallback_pool_size=2,
        aux_fallback1_api_key="k1", aux_fallback1_api_base="https://m1.example/v1",
        aux_fallback1_model="gemini-2.5-flash",
        aux_fallback2_api_key="k2", aux_fallback2_api_base="https://m2.example/v1",
        aux_fallback2_model="gemini-3.1-flash-lite",
        aux_fallback3_api_key="k3", aux_fallback3_api_base="https://m3.example/v1",
        aux_fallback3_model="deepseek-flash")
    calls = []
    fake = _model_fake({
        "a": RuntimeError("a挂了"), "b": RuntimeError("b挂了"),
        "gemini-2.5-flash": RuntimeError("2.5挂了"),
        "gemini-3.1-flash-lite": "3.1回答",
        "deepseek-flash": "deepseek回答",
    }, calls)
    monkeypatch.setattr(config, "_aux_clients_cache", None)
    monkeypatch.setattr(config, "get_driver", lambda: SimpleNamespace(config=settings))
    monkeypatch.setattr(config, "aux_enabled", lambda: True)
    monkeypatch.setattr(config, "_mk_client", lambda *args, **kwargs: fake)
    monkeypatch.setattr(config.random, "shuffle", lambda xs: None)

    client, _ = config.aux_clients_or(lambda: pytest.fail("不该回主链"))
    chain = client.chat.completions
    assert chain._pool_size == 2 and chain._fallback_pool_size == 2
    assert chain._fallback_pool_end == 4
    assert [layer[1] for layer in chain._layers] == [
        "a", "b", "gemini-2.5-flash", "gemini-3.1-flash-lite", "deepseek-flash"]
    resp = asyncio.run(chain.create(model="a"))
    assert extract_chat_content(resp) == "3.1回答"
    assert calls == ["a", "b", "gemini-2.5-flash", "gemini-3.1-flash-lite"]

    # 第二层池内健康度/冷却优先，且仍排在顺序兜底的 deepseek 前面
    chain._consecutive[2] = 2
    assert chain._pick_pool()[2:] == [(3, False), (2, False), (4, False)]
    chain._down_until[2] = float("inf")
    assert chain._pick_pool()[2:] == [(3, False), (4, False)]


async def test_fallback_pool_gets_shared_fallback_budget(monkeypatch):
    seen_limits = []

    async def create(**kwargs):
        raise RuntimeError("down")

    async def wait_for(request, timeout):
        seen_limits.append(timeout)
        return await request

    monkeypatch.setattr(config.asyncio, "wait_for", wait_for)
    monkeypatch.setattr(config.random, "shuffle", lambda xs: None)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    chain = _ChainCompletions(
        [(client, m, m) for m in ("p1", "p2", "f1", "f2", "ds")],
        randomized=True, pool_size=2, fallback_pool_size=2,
        pool_budget=1, fallback_budget=90)
    with pytest.raises(Exception):
        await chain.create(model="x")
    # 池内两层各 1s；备用池 + deepseek 三层共享 90s 独立预算（首次分到约 30s）
    assert seen_limits[:2] == [1.0, 1.0]
    assert len(seen_limits) == 5
    assert seen_limits[2] == pytest.approx(30.0, abs=0.1)
    assert all(1.0 < x <= 90.0 for x in seen_limits[2:])


def test_understanding_chain_borrows_aux_fallback_pool(monkeypatch):
    cfg = SimpleNamespace(
        understanding_api_key="k0", understanding_api_base="https://s3.invalid/v1",
        understanding_model="z-ai/glm-5.3-flash",
        reply_api_key="k1", reply_api_base="https://s3.invalid/v1",
        reply_model="deepseek-v4.1-flash",
        aux_fallback_pool_size=2,
        aux_fallback1_api_key="a1", aux_fallback1_api_base="https://mzl.invalid/v1",
        aux_fallback1_model="gemini-2.5-flash",
        aux_fallback2_api_key="a2", aux_fallback2_api_base="https://wish.invalid/v1",
        aux_fallback2_model="gemini-3.1-flash-lite",
        aux_fallback3_api_key="a3", aux_fallback3_api_base="https://ds.invalid/v1",
        aux_fallback3_model="deepseek-flash",
    )
    monkeypatch.setattr(config, "_understanding_clients_cache", None)
    monkeypatch.setattr(config, "get_driver", lambda: SimpleNamespace(config=cfg))
    monkeypatch.setattr(config, "_mk_client", lambda *a, **k: SimpleNamespace())
    monkeypatch.setattr(config.random, "shuffle", lambda xs: xs.reverse())

    chain = config._get_understanding_clients().chat.completions
    assert [l[1] for l in chain._layers] == [
        "z-ai/glm-5.3-flash", "deepseek-v4.1-flash",
        "gemini-2.5-flash", "gemini-3.1-flash-lite", "deepseek-flash"]
    assert (chain._fallback_pool_start, chain._fallback_pool_size,
            chain._fallback_pool_end) == (2, 2, 4)
    # 专用链顺序不变，第二层池内部随机，池后顺序兜底
    assert [i for i, _ in chain._pick()] == [0, 1, 3, 2, 4]
    chain._consecutive[3] = 2
    assert [i for i, _ in chain._pick()] == [0, 1, 2, 3, 4]


def test_aux_pool_tries_all_pool_models_before_fallback(monkeypatch):
    settings = _pool_settings(aux_fallback1_api_key="k1",
                              aux_fallback1_api_base="https://fb.example/v1",
                              aux_fallback1_model="paid")
    calls = []
    fake = _model_fake({"a": RuntimeError("a挂了"), "b": RuntimeError("b挂了"),
                        "paid": "备用回答"}, calls)
    monkeypatch.setattr(config, "_aux_clients_cache", None)
    monkeypatch.setattr(config, "get_driver", lambda: SimpleNamespace(config=settings))
    monkeypatch.setattr(config, "aux_enabled", lambda: True)
    monkeypatch.setattr(config, "_mk_client", lambda *args, **kwargs: fake)
    monkeypatch.setattr(config.random, "shuffle", lambda xs: None)

    client, _ = config.aux_clients_or(lambda: pytest.fail("不该回主链"))
    chain = client.chat.completions
    assert len(chain._layers) == 3, "池内 2 个 + AUX_FALLBACK1 一个"
    assert chain._pool_size == 2
    assert chain._fallback_budget == config._AUX_FALLBACK_BUDGET_SEC
    resp = asyncio.run(chain.create(model="a"))
    assert extract_chat_content(resp) == "备用回答"
    assert calls == ["a", "b", "paid"], "池内两个都试过，才轮到备用端点"


def test_pool_prefers_healthy_models_and_capped_timeouts_do_not_downline():
    chain = _ChainCompletions(
        [(SimpleNamespace(), "a", "a"), (SimpleNamespace(), "b", "b"),
         (SimpleNamespace(), "paid", "paid")],
        randomized=True, pool_size=2, pool_budget=30, fallback_budget=30)
    chain._consecutive[0] = 2                       # a 真失败过，b 是健康的
    assert chain._pick_pool() == [(1, True), (0, True), (2, False)]

    chain._record_capped(0)                         # 我们自己把 a 掐断
    assert 0 not in chain._down_until, "本轮预算没等到 ≠ 线路挂了，不能下线"
    assert chain._slow[0] == 1


def test_pool_capped_timeout_still_reaches_fallback(monkeypatch):
    calls = []

    async def create(**kwargs):
        calls.append(kwargs.get("model"))
        if kwargs.get("model") == "slow":
            await asyncio.sleep(0.05)
            return _ok("太慢")
        return _ok("备用回答")

    client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=create)))
    chain = _ChainCompletions([(client, "slow", "slow"), (client, "paid", "paid")],
                              randomized=True, pool_size=1, pool_budget=0.01,
                              fallback_budget=5.0)
    resp = asyncio.run(chain.create(model="slow"))
    assert extract_chat_content(resp) == "备用回答"
    assert calls == ["slow", "paid"]
    assert 0 not in chain._down_until
    assert chain._slow.get(0, 0) == 1


def test_pool_and_fallback_all_timing_out_reports_pool_timeout():
    async def create(**kwargs):
        await asyncio.sleep(0.05)
        return _ok("晚到")

    client = SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=create)))
    chain = _ChainCompletions([(client, "slow", "slow"), (client, "paid", "paid")],
                              randomized=True, pool_size=1, pool_budget=0.01,
                              fallback_budget=0.01)
    with pytest.raises(asyncio.TimeoutError, match="辅助模型池超时"):
        asyncio.run(chain.create(model="slow"))



async def test_vision_pool_shares_models_but_not_params_or_health(monkeypatch):
    cfg = _pool_settings(aux_model_pool="agnes-3.0-flash,agnes-2.5-flash",
                         vision_use_aux_pool=1, vision_pool_budget_sec=17,
                         aux_fallback_budget_sec=0, aux_fallback1_api_key="fake",
                         aux_fallback1_api_base="https://fb.invalid", aux_fallback1_model="paid")
    calls = []

    async def create(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise asyncio.TimeoutError()
        return _ok("看到了")

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(config, "_vision_client_cache", None)
    monkeypatch.setattr(config, "_aux_clients_cache", None)
    monkeypatch.setattr(config, "get_driver", lambda: SimpleNamespace(config=cfg))
    monkeypatch.setattr(config, "aux_enabled", lambda: True)
    monkeypatch.setattr(config, "_mk_client", lambda *a, **kw: fake)
    monkeypatch.setattr(config.random, "shuffle", lambda xs: None)
    text = config._get_aux_clients()[0].chat.completions
    vision = config.get_vision_client().chat.completions
    assert len(text._layers) == len(vision._layers) == 2
    assert text is not vision and vision._pool_budget == 17
    await vision.create(model="old", extra_body={"reasoning_effort": "low"})
    assert [c["model"] for c in calls] == cfg.aux_model_pool.split(",")
    assert calls[0]["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert "extra_body" not in calls[1]
    assert not text._slow and vision._slow


async def test_pool_each_model_gets_full_timeout_and_own_params(monkeypatch):
    seen, limits = [], []
    async def create(**params):
        seen.append(params)
        if len(seen) == 1:
            raise asyncio.TimeoutError()
        return _ok("ok")

    async def record_timeout(request, timeout):
        limits.append(timeout)
        return await request

    monkeypatch.setattr(config.asyncio, "wait_for", record_timeout)
    monkeypatch.setattr(config.random, "shuffle", lambda xs: None)
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    chain = _ChainCompletions([(client, m, m) for m in ("minimaxai/minimax-m3.1-flash", "b")],
                              randomized=True, pool_size=2, pool_budget=50)
    await chain.create(model="unused", **constants.THINKING_DISABLED)
    assert limits == [50, 50]
    assert seen[0] == {"model": "minimaxai/minimax-m3.1-flash"}
    assert seen[1] == {"model": "b", **constants.THINKING_DISABLED}


async def test_pool_shared_limits_and_cancel(monkeypatch):
    from src.plugins.chatbot import aux_runtime
    from collections import Counter
    monkeypatch.setattr(aux_runtime, "slots", aux_runtime.PoolSlots())
    monkeypatch.setattr(config.random, "shuffle", lambda xs: None)
    entered = asyncio.Event()
    gate = asyncio.Event()
    seen = []

    async def create(model):
        seen.append(model)
        if len(seen) == 4:
            entered.set()
        await gate.wait()
        return _ok("ok")

    mock = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    layers = [(mock, name, name) for name in "ab"]
    chains = [_ChainCompletions(layers, randomized=True, pool_size=2, vision_pool=v)
              for v in (False, True)]
    jobs = [asyncio.create_task(chains[i % 2].create(model="unused")) for i in range(7)]
    try:
        await asyncio.wait_for(entered.wait(), 1)
        assert seen == ["a", "b", "a", "b"]
        assert aux_runtime.slots.active == Counter(a=2, b=2)
        jobs[0].cancel()
        jobs[-1].cancel()
        await asyncio.gather(jobs[0], jobs[-1], return_exceptions=True)
        gate.set()
        await asyncio.wait_for(asyncio.gather(*jobs[1:-1]), 1)
        assert len(seen) == 6
        assert not aux_runtime.slots.active and not aux_runtime.slots.waiters
    finally:
        gate.set()
        await asyncio.gather(*jobs, return_exceptions=True)


async def test_pool_global_cap_and_latency(monkeypatch):
    from src.plugins.chatbot import aux_runtime
    monkeypatch.setattr(aux_runtime, "slots", aux_runtime.PoolSlots())
    monkeypatch.setattr(config.random, "shuffle", lambda xs: None)
    monkeypatch.setenv("AUX_MAX_CONCURRENCY", "2")
    calls = []
    gate = asyncio.Event()
    ready = asyncio.Event()

    async def create(model):
        calls.append(model)
        if len(calls) == 2:
            ready.set()
        await gate.wait()
        return _ok("ok")

    mock = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    chain = _ChainCompletions([(mock, m, m) for m in "abc"], randomized=True, pool_size=3)
    chain._latency.update({0: 18, 1: 4, 2: 9})
    jobs = [asyncio.create_task(chain.create(model="unused")) for _ in range(3)]
    try:
        await asyncio.wait_for(ready.wait(), 1)
        assert sum(aux_runtime.slots.active.values()) == 2
    finally:
        gate.set()
        await asyncio.gather(*jobs)
    assert calls[:2] == ["b", "c"]


async def test_parallel_failure_cancels_other_work():
    from src.plugins.chatbot import aux_runtime
    ended = asyncio.Event()

    async def blocked():
        try:
            await asyncio.Event().wait()
        finally:
            ended.set()

    async def fail():
        raise ValueError("stop")

    with pytest.raises(ValueError):
        await aux_runtime.parallel(("a", blocked()), ("b", fail()))
    assert ended.is_set()


async def test_aux_site_failure_skips_siblings_then_uses_ordered_backups(monkeypatch):
    import httpx
    from openai import APIConnectionError
    from src.plugins.chatbot import aux_runtime
    error = APIConnectionError(request=httpx.Request("POST", "https://example.invalid"))
    error.__cause__ = httpx.ConnectError("offline")
    calls = []
    pool = _model_fake({"a": error, "b": "unexpected"}, calls)
    backup = _model_fake({"gemini": RuntimeError("unavailable"), "deepseek": "ok"}, calls)
    monkeypatch.setattr(config.random, "shuffle", lambda items: None)
    chain = _ChainCompletions([(pool, "a", "a"), (pool, "b", "b"),
                               (backup, "gemini", "gemini"), (backup, "deepseek", "deepseek")],
                              randomized=True, pool_size=2, fallback_budget=30)
    assert extract_chat_content(await chain.create(model="unused")) == "ok"
    assert calls == ["a", "gemini", "deepseek"]
    assert not aux_runtime.slots.active


async def test_vision_model_pool_overrides_aux_pool_for_vision_only(monkeypatch):
    cfg = _pool_settings(aux_model_pool="text-only,agnes-3.0-flash",
                         vision_model_pool="agnes-3.0-flash,agnes-2.5-flash",
                         vision_use_aux_pool=1, vision_pool_budget_sec=17,
                         aux_fallback_budget_sec=0)
    calls = []
    fake = _model_fake({"agnes-3.0-flash": "a", "agnes-2.5-flash": "b",
                        "text-only": "c"}, calls)
    monkeypatch.setattr(config, "_vision_client_cache", None)
    monkeypatch.setattr(config, "_aux_clients_cache", None)
    monkeypatch.setattr(config, "get_driver", lambda: SimpleNamespace(config=cfg))
    monkeypatch.setattr(config, "aux_enabled", lambda: True)
    monkeypatch.setattr(config, "_mk_client", lambda *a, **kw: fake)
    monkeypatch.setattr(config.random, "shuffle", lambda xs: None)
    vision = config.get_vision_client().chat.completions
    assert [layer[1] for layer in vision._layers] == ["agnes-3.0-flash", "agnes-2.5-flash"]
    assert config.vision_pool_total_budget() == 34
    text = config._get_aux_clients()[0].chat.completions
    assert [layer[1] for layer in text._layers] == ["text-only", "agnes-3.0-flash"]


async def test_reply_pool_tries_heterogeneous_pool_then_ordered_fallbacks(monkeypatch):
    cfg = SimpleNamespace(
        reply_pool1_api_base="https://p1.invalid/v1", reply_pool1_api_key="k1",
        reply_pool1_model="m1",
        reply_pool2_api_base="https://p2.invalid/v1", reply_pool2_api_key="k2",
        reply_pool2_model="m2",
        reply_fallback1_api_base="https://fb1.invalid/v1", reply_fallback1_api_key="kf1",
        reply_fallback1_model="fb1",
        reply_fallback2_api_base="https://fb2.invalid/v1", reply_fallback2_api_key="kf2",
        reply_fallback2_model="fb2",
    )
    used, fail = [], {"m1", "m2"}

    def make_client(key, base, **kw):
        async def create(**kwargs):
            used.append((base, kwargs["model"], kwargs))
            if kwargs["model"] in fail:
                raise RuntimeError("down")
            return _ok(f"from-{kwargs['model']}")
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(config, "_reply_clients_cache", None)
    monkeypatch.setattr(config, "get_driver", lambda: SimpleNamespace(config=cfg))
    monkeypatch.setattr(config, "_mk_client", make_client)
    monkeypatch.setattr(config.random, "shuffle", lambda xs: None)

    assert config.reply_enabled() is True, "只有池、没有 REPLY_API_KEY 也算启用"
    client, _ = config._get_reply_clients()
    chain = client.chat.completions
    assert chain._pool_size == 2 and chain._randomized
    assert [l[2] for l in chain._layers] == [
        "m1（p1.invalid）", "m2（p2.invalid）",
        "fb1（fb1.invalid）", "fb2（fb2.invalid）",
    ]
    assert chain._layers[0][0] is not chain._layers[1][0], "不同端点各自建 client"

    resp = await chain.create(model="caller", messages=[])
    assert extract_chat_content(resp) == "from-fb1"
    assert used[0][0] == "https://p1.invalid/v1"
    assert used[-1][1] == "fb1"

    used.clear()
    fail.discard("m2")
    resp = await chain.create(model="caller", messages=[])
    assert extract_chat_content(resp) == "from-m2"
    assert [u[1] for u in used] == ["m1", "m2"]


async def test_reply_pool_drops_unsupported_params_per_model(monkeypatch):
    cfg = SimpleNamespace(
        reply_pool1_api_base="https://mzl.invalid/v1", reply_pool1_api_key="k",
        reply_pool1_model="gemini-2.5-flash",
    )
    seen = []

    def make_client(key, base, **kw):
        async def create(**kwargs):
            seen.append(kwargs)
            return _ok("ok")
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))

    monkeypatch.setattr(config, "_reply_clients_cache", None)
    monkeypatch.setattr(config, "get_driver", lambda: SimpleNamespace(config=cfg))
    monkeypatch.setattr(config, "_mk_client", make_client)

    client, _ = config._get_reply_clients()
    resp = await client.chat.completions.create(
        model="caller", messages=[], temperature=0.85, frequency_penalty=0.3,
        max_tokens=4096, extra_body={"thinking": {"type": "disabled"}},
        reasoning_effort="none")
    assert extract_chat_content(resp) == "ok"
    kw = seen[0]
    assert kw["model"] == "gemini-2.5-flash"
    assert "reasoning_effort" not in kw and "extra_body" not in kw
    assert kw["temperature"] == 0.85 and kw["frequency_penalty"] == 0.3


async def test_aux_vision_backup_only_uses_gemini(monkeypatch):
    cfg = _pool_settings(vision_fallback_to_gemini=1, vision_use_aux_pool=1,
                         aux_fallback_budget_sec=30, vision_pool_budget_sec=50,
                         aux_fallback1_api_key="fake", aux_fallback1_api_base="https://fb.invalid",
                         aux_fallback1_model="gemini-test", aux_fallback2_api_key="fake",
                         aux_fallback2_model="deepseek-flash")
    calls = []
    fake = _model_fake({"a": RuntimeError(), "b": RuntimeError(), "gemini-test": "ok"}, calls)
    monkeypatch.setattr(config, "_vision_client_cache", None)
    monkeypatch.setattr(config, "get_driver", lambda: SimpleNamespace(config=cfg))
    monkeypatch.setattr(config, "_mk_client", lambda *a, **kw: fake)
    monkeypatch.setattr(config.random, "shuffle", lambda items: None)
    chain = config.get_vision_client().chat.completions
    assert config.vision_pool_total_budget() == 130
    assert [layer[1] for layer in chain._layers] == ["a", "b", "gemini-test"]
    assert extract_chat_content(await chain.create(model="unused")) == "ok"
    assert calls == ["a", "b", "gemini-test"]
    cfg.aux_fallback1_model = "deepseek-flash"
    assert config._vision_backup() is None
