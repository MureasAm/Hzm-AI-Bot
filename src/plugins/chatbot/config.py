"""NoneBot 全局配置读取助手 + API 客户端工厂。

.env.prod 里的 `WEATHER_KEY` 会被 NoneBot 小写化为 config 属性 `weather_key`。
此处统一提供带默认值的读取，供感知模块（context_probe / vision / bili_bridge）使用；
API 客户端工厂（_get_clients / _get_model_name）也在此，core / routing 共用，
避免 core ↔ routing 循环依赖。
"""
import asyncio
from . import aux_runtime
import random
import contextvars
import json
import os
import re
import time
import urllib.request

import httpx
from nonebot import get_driver
from openai import (
    AsyncOpenAI, RateLimitError, APIConnectionError, APITimeoutError,
    AuthenticationError, PermissionDeniedError, NotFoundError, BadRequestError,
)

from .constants import (
    VISION_MODEL, VISION_EXTRA_PARAMS, PUSH_INTERVAL, BILI_INTERVAL, WEATHER_BASE_URL,
    DEEPSEEK_BASE_URL, ZHIPU_BASE_URL, DEFAULT_MODEL, PROJECT_ROOT, LLM_TIMEOUT_SEC,
    MODEL_EXTRA_PARAMS, MODEL_PARAM_DROPS,
)


def get_config(name: str, default=None):
    """读取 NoneBot 全局配置项，未配置或异常时返回 default。"""
    try:
        value = getattr(get_driver().config, name, None)
        return value if value not in (None, "") else default
    except Exception:
        return default


def get_flag(name: str, default: str = "0") -> str:
    """读布尔/字符串开关：先看 os.environ，再看 NoneBot config（小写属性）。

    为什么需要（2026-10-27）：`.env.prod` 的值只会进 NoneBot 的 config，
    不会自动写进 `os.environ`。只读 os.environ 的开关（如 INJECTION_V3）
    在 `.env.prod` 里写了等于没写。
    """
    value = os.environ.get(name)
    if value is None:
        value = get_config(name.lower())
    return default if value is None else str(value)


def _budget_sec(name: str, default: float) -> float:
    """读秒数预算（`AUX_POOL_BUDGET_SEC` 这类），坏值/缺省回落到默认。"""
    try:
        return float(get_flag(name, str(default)))
    except (TypeError, ValueError):
        return float(default)


# ==================== API 客户端（惰性初始化） ====================
# 延迟到首次使用时才读取 config 并创建客户端，
# 保证模块可被独立导入（便于测试），不依赖 NoneBot 已初始化。
_clients_cache = None

# ==================== 系统代理变化自动重建（2026-11-17） ====================
# 踩坑：VPN（智能模式）每次重连都会换本地代理端口（实测 60644→56828→62442），
# 而 OpenAI/httpx 客户端在**创建时**记住代理。端口一变，所有已建客户端永久指向死端口，
# 中转/v4.1/u-ai 全部连不上，链只能落到直连可达的 DeepSeek 官方——表现就是
# “一开 VPN 日志就波动、u-ai 永远不被调用”，且只有重启 bot 才能恢复。
# 这里在每次取客户端前看一眼系统代理指纹；变了就丢弃所有客户端缓存，下次按新端口重建。
_proxy_fingerprint_seen = None


def _current_proxy_fingerprint() -> str:
    try:
        proxies = urllib.request.getproxies()
    except Exception:
        return ""
    return "|".join(f"{k}={proxies[k]}" for k in sorted(proxies))


def _invalidate_clients_if_proxy_changed() -> bool:
    """系统代理变了就清空客户端缓存；返回是否重建。"""
    global _proxy_fingerprint_seen, _clients_cache, _aux_clients_cache
    global _reply_clients_cache, _vision_client_cache, _understanding_clients_cache
    fp = _current_proxy_fingerprint()
    if _proxy_fingerprint_seen is None:
        _proxy_fingerprint_seen = fp
        return False
    if fp == _proxy_fingerprint_seen:
        return False
    _proxy_fingerprint_seen = fp
    _clients_cache = None
    _aux_clients_cache = None
    _reply_clients_cache = None
    _vision_client_cache = None
    _understanding_clients_cache = None
    print(f"[代理] 系统代理已变化，重建 LLM 客户端（{fp or '直连'}）")
    return True

# 降级链：某一层失败之后，**隔多久才再回头试它**（秒）。两档，因为两种失败的代价差几十倍：
#
# - **线路挂了**（服务端 5xx / 超时）→ `LLM_CHAIN_RETRY_SEC`（默认 180 = 3 分钟）回头**探一次**。
#   探一次的代价只有 ~0.3~1s（`max_retries=0`，见 `_mk_client`），所以值得探勤一点，线路一好就自己回来。
#   ⚠️ **原来是 600 秒**，2026-10-15 用户反馈"十多分钟都走下一层，是不是太长了"——是的：
#   一次失败探一次的代价才 1 秒，锁 10 分钟纯属浪费，而且**这 10 分钟的调用全落到更贵的层上**。
# - **抖了一下**（HTTP 200 但响应不能用：没有 choices / 正文空）→ `LLM_CHAIN_FLAKY_SEC`
#   （默认 60 = 1 分钟）**马上再试**。这一档代价大得多（可能要等到超时，实测最长 60s+），
#   但这一层**多半是好的**（实测 6 次里 1 次卡死、其余毫秒级正常），
#   所以别让它因为抖一下就离场十分钟。
#
# ⚠️ 两档是**打开后的冷却时长**，不是“一次失败就打开”：
# 失败阈值见下面的 `_CHAIN_FAIL_*`。设成 0 = 打开后本次进程内不回头。
#
# 2026-11-14 用户定：主回复链切层要更保守——**长时间**再尝试回到前面层数。
# 硬失败（5xx/400 等）300 秒、软失败（429/超时/连接/空正文）180 秒。
# 单次失败仍然只在本轮落到下一层（第 1 层失败先拿官方 DeepSeek 兜这一次），不改层级状态。
_CHAIN_RETRY_SEC = float(os.environ.get("LLM_CHAIN_RETRY_SEC", "300") or 300)
_CHAIN_FLAKY_SEC = float(os.environ.get("LLM_CHAIN_FLAKY_SEC", "180") or 180)

# 线路健康阈值（2026-11-13 用户定）：**一次失败不再直接下线**。
# 本轮调用仍然立刻降级（否则这轮没回复），但这一层是否"挂"由滑动窗口决定：
#   · 连续 3 次失败，或 60 秒内 ≥5 次失败且尝试 ≥5 次（失败率 ≥50%）→ 打开；
#   · 401/403/404、model_not_found、supported API model 这类永久错误 → 立即打开；
#   · 超时/200 空正文 → 2 次就打开（每次代价高，别撞 5 次）；
#   · 成功一次清空连续失败计数；冷却结束只放一个探测请求（半开）。
_CHAIN_FAIL_CONSECUTIVE = int(os.environ.get("LLM_CHAIN_FAIL_CONSECUTIVE", "3") or 3)
_CHAIN_FAIL_WINDOW_SEC = float(os.environ.get("LLM_CHAIN_FAIL_WINDOW_SEC", "60") or 60)
_CHAIN_FAIL_COUNT = int(os.environ.get("LLM_CHAIN_FAIL_COUNT", "5") or 5)
_CHAIN_FAIL_MIN_ATTEMPTS = int(os.environ.get("LLM_CHAIN_FAIL_MIN_ATTEMPTS", "5") or 5)
_CHAIN_PERMANENT_SEC = float(os.environ.get("LLM_CHAIN_PERMANENT_SEC", "600") or 600)
_CHAIN_TIMEOUT_FAILS = int(os.environ.get("LLM_CHAIN_TIMEOUT_FAILS", "2") or 2)
_CHAIN_SHAPE_FAILS = int(os.environ.get("LLM_CHAIN_SHAPE_FAILS", "2") or 2)

# 池内每个模型独立计时，备用端点共享另一段预算。
_AUX_POOL_BUDGET_SEC = 50.0
_AUX_FALLBACK_BUDGET_SEC = 30.0
# 主回复模型池（与辅助池同机制，预算/并发单独配置）
_REPLY_POOL_BUDGET_SEC = 50.0
_REPLY_FALLBACK_BUDGET_SEC = 30.0
_reply_pool_slots = aux_runtime.PoolSlots()


_REASONING_TAG = r"</?think(?:ing)?[ \t]*>"
_LEADING_REASONING_TAG_RE = re.compile(_REASONING_TAG, re.IGNORECASE)
_LEADING_REASONING_BLOCK_RE = re.compile(
    r"<(?P<tag>think(?:ing)?)[ \t]*>"
    rf"(?:(?!{_REASONING_TAG}).)*"
    r"</(?P=tag)[ \t]*>",
    re.IGNORECASE | re.DOTALL,
)


def strip_reasoning_prefix(content: str) -> str:
    """提取未引用的首部思考块之后的正文。配对不明时没有可信的正文边界。"""
    text = content.strip()
    while _LEADING_REASONING_TAG_RE.match(text):
        block = _LEADING_REASONING_BLOCK_RE.match(text)
        if not block:
            return ""
        text = text[block.end():].lstrip(" \t\r\n，,：:")
    return text


def _bad_shape_reason(resp) -> str:
    """响应形状不能用就返回一句人话原因；正常返回空串。

    判据跟 `extract_chat_content` 保持一致（那边抛什么，这里就当哪类坏）：
    没有 choices / content 是 None / 正文是空的（思考吃光 max_tokens 那种）。

    ⚠️ 原生 tool_calls 的响应 content 通常就是 None——它**不是坏响应**。
    不认它，工具轮第一跳会被当成“模型抖了”软降级，整条工具路径静默失效。
    """
    choices = getattr(resp, "choices", None)
    if not choices:
        return "上游没返回 choices"
    message = getattr(choices[0], "message", None)
    if getattr(message, "tool_calls", None):
        return ""
    content = getattr(message, "content", None)
    if content is None:
        return "content 是 None"
    text = str(content).strip()
    if not strip_reasoning_prefix(text):
        return "思考标记后无可用正文" if text else "正文是空的"
    return ""


def _mk_client(api_key, base_url, max_retries=0, timeout=None):
    """建一个对话客户端——**参数全仓只有这一处**，因为有两个反直觉的默认值要改：

    - `max_retries=0`：SDK 默认自己重试 2 次。**我们的链就是重试机制**，
      这两层内部重试纯属白等：实测同一条死线路 3.7s →（retries=1）2.0s →（retries=0）**1.1s**。
      也正是这两秒多，当初逼出了"粘性不回头"这个更糟的方案。
      **例外**：视觉客户端传 `max_retries=2`——它不走链，furry.vg 这类中转偶发
      连接重置（实测 1/10），单次失败就丢整张图的描述，值得让 SDK 自己重试。
    - `timeout=90`：SDK 默认 600s。上游偶发**只是卡住不返回**（实测 luna 6 次里 1 次挂到 60s+），
      不设超时的话，这一轮会**干等十分钟**才轮到降级——用户只看到"她不回话"。
      （90s 是给正常长回复留的余量：真实主回复实测都在 30s 内。）
    """
    return AsyncOpenAI(api_key=api_key, base_url=base_url,
                       max_retries=max_retries,
                       timeout=LLM_TIMEOUT_SEC if timeout is None else timeout)


def _drop_model_params(payload, model):
    """去掉 `MODEL_PARAM_DROPS` 里该模型不能接受的参数（`reasoning_effort` / `extra_body.x`）。"""
    drops = MODEL_PARAM_DROPS.get(model or "")
    if not drops:
        return payload
    payload = dict(payload)
    for path in drops:
        if path == "reasoning_effort":
            payload.pop("reasoning_effort", None)
        elif path.startswith("extra_body."):
            key = path.split(".", 1)[1]
            body = dict(payload.get("extra_body") or {})
            body.pop(key, None)
            if body:
                payload["extra_body"] = body
            else:
                payload.pop("extra_body", None)
    return payload


# **这一轮到底是哪一层答的**（整条标签，形如 `gemini-3.1-flash-lite（linkapi.ai）`）。
# 为什么需要（2026-10-15）：链变成三个端点之后，光看模型名分不出是哪个站——
# 而两个站可能挂着**同名不同价**的模型（比如 3.8-flash 两家都有）。日志和账本都得带上它。
_SERVED_BY = contextvars.ContextVar("llm_served_by", default="")
# 这次调用花了多久：(id(resp), 毫秒)。链路**总耗时**（含降级前失败那几层）——用户等的就是这个。
# 为什么要（2026-10-19）：账本只有 token 没有耗时，"一轮回复的时间花在哪一环"量不出来。
# 绑 id(resp) 是为了只记到**这次**响应上，不会串到别的调用（如不走链的视觉客户端）。
_LATENCY = contextvars.ContextVar("llm_latency", default=(0, 0))


class _ChainCompletions:
    """`client.chat.completions.create` 的包装：**按顺序试一串模型/端点，自动降级**。

    为什么要它（2026-10-14 实测）：中转站的 gemini 线路从 13:00 起**整条 500 挂了 75 分钟**，
    而 bot 只会一轮一轮地回兜底文案——**端点/模型级故障不该让整只 bot 变哑巴**。

    链的形状由 `.env.prod` 决定（2026-11-10：主链 DeepSeek 官方 → u-ai gemini；
    辅助链 u-ai gemini）。各层用**同一套参数**喂（`THINKING_DISABLED` +
    `reasoning_effort=none` 实测都吃），只是换 model/端点。
    全链都挂了 → 照原样把最后一个异常抛出去（调用方照旧兜底成一句人话）。

    ⚠️ **单次失败只让本轮降级，不立刻下线**（2026-11-13 用户定）：
    一次瞬时抖动不该把整层切走。本轮仍然试下一层保证有回复，但这一层是否“挂了”
    由滑动窗口决定——连续 3 次失败，或 60 秒内 5 次失败（尝试 ≥5、失败率 ≥50%）才打开；
    401/403/404、model_not_found 这类永久错误立即打开；超时/200 空正文 2 次就打开。
    打开后冷却 60s（网络/限流）或 180s（其它），冷却结束只放**一个**半开探测请求；
    探测成功彻底恢复，失败重新打开。

    **辅助模型池**（2026-12-13）：`randomized=True` 且 `pool_size>0` 时，前 `pool_size` 层
    是池内模型、后面是 `AUX_FALLBACK*`。池内按健康度排序、同站连接或鉴权失败直接跳到备用端点；
    池内单模型上限与备用段总预算分别配置（`_AUX_POOL_BUDGET_SEC` / `_AUX_FALLBACK_BUDGET_SEC`）。
    池段由 `asyncio.wait_for` 掐断的超时只降排序、**不打开线路**（那是我们等不及，不是它挂了）。
    """

    def __init__(self, layers, cooldown=None, *, randomized=False,
                 pool_size: int = 0, pool_budget=None, fallback_budget=None,
                 fallback_pool_size: int = 0, fallback_pool_start: int | None = None,
                 vision_pool=False,
                 total_limit=None, model_limit=None, slots=None, timeout_message=None):
        self._vision_pool = vision_pool
        self._slots = slots if slots is not None else aux_runtime.slots
        self._timeout_message = timeout_message or (
            "视觉模型池超时" if vision_pool else "辅助模型池超时")
        self._latency = {}
        if pool_size:
            self._total_limit = max(1, int(
                total_limit if total_limit is not None
                else _budget_sec("AUX_MAX_CONCURRENCY", 4)))
            self._model_limit = max(1, int(
                model_limit if model_limit is not None
                else _budget_sec("AUX_MODEL_MAX_CONCURRENCY", 2)))
        self._randomized = randomized
        # [(client, model, label, extra_params?), ...]，第 0 层是主。
        # 三元组也收（`extra_params` 补 None）——测试和"没有特殊参数"的层都这么写。
        self._layers = [tuple(l) + (None,) * (4 - len(l)) if len(l) < 4 else tuple(l)
                        for l in layers]
        # cooldown = **硬失败**达到阈值后隔多久再回头试这一层；0 = 本次进程内不回头。
        self._cooldown = cooldown if cooldown is not None else _CHAIN_RETRY_SEC
        self._down_until: dict[int, float] = {}
        self._probing: set[int] = set()        # 正在探测（半开/全挂时同一层只放一个请求）
        self._probe_pending: set[int] = set()  # 已打开、等冷却结束后做一次半开探测
        self._outcomes: dict[int, list[tuple[float, bool]]] = {}  # (时间, 成功?)
        self._consecutive: dict[int, int] = {}
        # 本轮等待预算掐断的次数：只用来排序（慢的排后面），**不触发下线**。
        # 与 `_consecutive`（真正的失败）分开，免得"我们等不及"把健康但慢的模型判死。
        self._slow: dict[int, int] = {}
        self._last_i = 0             # 上次实际用的是第几层（用来打"降级 / 回到"那行日志）

        # 辅助模型池（2026-12-13）：前 `pool_size` 层是池内模型（健康度优先、池内全部
        # 试完才动后面的），其余层是 `AUX_FALLBACK*`。两段各有独立时间预算。
        self._pool_size = max(0, min(int(pool_size or 0), len(self._layers)))
        start = self._pool_size if fallback_pool_start is None else int(fallback_pool_start)
        self._fallback_pool_start = max(self._pool_size, min(start, len(self._layers)))
        self._fallback_pool_size = max(
            0, min(int(fallback_pool_size or 0),
                   len(self._layers) - self._fallback_pool_start))
        self._fallback_pool_end = self._fallback_pool_start + self._fallback_pool_size
        self._pool_budget = float(_AUX_POOL_BUDGET_SEC if pool_budget is None else pool_budget)
        self._fallback_budget = float(
            _AUX_FALLBACK_BUDGET_SEC if fallback_budget is None else fallback_budget)

    def _open(self, i: int, seconds: float) -> None:
        """把第 i 层打开一段时间；冷却结束后只允许一个请求做半开探测。"""
        self._down_until[i] = float("inf") if seconds <= 0 else time.monotonic() + seconds
        self._probe_pending.add(i)

    @staticmethod
    def _error_kind(e, *, shape: bool = False) -> str:
        """失败分类：permanent / timeout / shape / soft / hard。"""
        if shape:
            return "shape"
        if e is None:
            return "hard"
        if isinstance(e, (APITimeoutError, asyncio.TimeoutError)):
            return "timeout"           # 必须先于 APIConnectionError：它是子类
        if isinstance(e, (AuthenticationError, PermissionDeniedError, NotFoundError)):
            return "permanent"
        msg = str(e).lower()
        if any(x in msg for x in ("model_not_found", "no available channel",
                                  "supported api model")):
            return "permanent"
        if isinstance(e, BadRequestError):
            # 400 里只有"模型名/端点不支持"是永久错误；普通请求 400 不该让整层下线
            if "model" in msg and any(x in msg for x in ("not", "support", "available")):
                return "permanent"
            return "hard"
        if isinstance(e, (RateLimitError, APIConnectionError)):
            return "soft"
        return "hard"

    def _record_failure(self, i: int, e=None, *, soft: bool = False,
                        shape: bool = False) -> bool:
        """记一次失败；达到阈值才打开这一层。返回是否已打开。"""
        now = time.monotonic()
        self._consecutive[i] = self._consecutive.get(i, 0) + 1
        dq = self._outcomes.setdefault(i, [])
        dq.append((now, False))
        cutoff = now - _CHAIN_FAIL_WINDOW_SEC
        dq[:] = [x for x in dq if x[0] >= cutoff]

        kind = self._error_kind(e, shape=shape)
        if kind == "permanent":
            self._open(i, _CHAIN_PERMANENT_SEC)
            return True
        if kind in ("timeout", "shape"):
            limit = _CHAIN_TIMEOUT_FAILS if kind == "timeout" else _CHAIN_SHAPE_FAILS
            if self._consecutive[i] >= limit:
                self._open(i, _CHAIN_FLAKY_SEC)
                return True
            return False

        fails = sum(1 for _, ok in dq if not ok)
        total = len(dq)
        rate = (fails / total) if total else 0.0
        if self._consecutive[i] >= _CHAIN_FAIL_CONSECUTIVE or (
                fails >= _CHAIN_FAIL_COUNT and total >= _CHAIN_FAIL_MIN_ATTEMPTS
                and rate >= 0.5):
            self._open(i, _CHAIN_FLAKY_SEC if (soft or kind == "soft") else self._cooldown)
            return True
        return False

    def _record_capped(self, i: int) -> None:
        """本轮等待预算没等到（不是上游报错）：只降排序，**不打开线路**。

        为什么要分开（2026-12-13）：8 秒上限曾把 glm（实测 6~13s）两轮就判成"挂了"，
        冷却 180 秒里的半开探测又占满整池预算，健康但慢的模型反而永远排不上。
        """
        self._slow[i] = self._slow.get(i, 0) + 1

    def _record_success(self, i: int) -> None:
        """成功一次：清冷却、清连续失败；半开探测成功时彻底清空窗口。"""
        self._down_until.pop(i, None)
        self._consecutive[i] = 0
        self._slow.pop(i, None)
        if i in self._probe_pending:
            self._probe_pending.discard(i)
            self._outcomes[i] = []
            return
        now = time.monotonic()
        dq = self._outcomes.setdefault(i, [])
        dq.append((now, True))
        cutoff = now - _CHAIN_FAIL_WINDOW_SEC
        dq[:] = [x for x in dq if x[0] >= cutoff]

    def _pick(self):
        """挑这次要试的层：跳过已打开的；冷却结束的层只放一个半开探测。

        全挂时按**冷却最早到期**排，同一层同一时刻只放一个请求（`_probing`）——
        群聊一轮十几路并发，不该同时撞同一个刚恢复的层。
        有第二层模型池时，池内层打乱后按健康度排序，只在走到该段时才随机分担。
        """
        now = time.monotonic()
        def _alive_one(i):
            if now < self._down_until.get(i, 0.0):
                return False
            return not (i in self._probe_pending and i in self._probing)

        before = [i for i in range(0, self._fallback_pool_start) if _alive_one(i)]
        fb = [i for i in range(self._fallback_pool_start, self._fallback_pool_end)
              if _alive_one(i)]
        if fb:
            random.shuffle(fb)
            fb.sort(key=lambda i: self._consecutive.get(i, 0) + self._slow.get(i, 0))
        after = [i for i in range(self._fallback_pool_end, len(self._layers))
                 if _alive_one(i)]
        if before or fb or after:
            return [(i, self._layers[i]) for i in before + fb + after]
        order = sorted(range(len(self._layers)),
                       key=lambda i: self._down_until.get(i, 0.0))
        for i in order:
            if i not in self._probing:
                return [(i, self._layers[i])]
        # 全都在探测中：退回最后一层，至少让请求有地方去（本轮不再重复探别的层）
        return [(order[-1], self._layers[order[-1]])]

    def _alive(self, indexes):
        """这些层里当前能试的（跳过冷却中/正在被别人探测的）。"""
        now = time.monotonic()
        out = []
        for i in indexes:
            if now < self._down_until.get(i, 0.0):
                continue
            if i in self._probe_pending and i in self._probing:
                continue
            out.append(i)
        return out

    def _pick_pool(self):
        """辅助模型池的尝试顺序：先池内模型，再按配置顺序尝试备用端点。

        池内顺序按健康度：真正失败过的、以及本轮预算掐断过的层排后面；
        同等健康度之间保持随机（避免总打同一家）。返回 [(层号, 是否池内), ...]。
        """
        pool_n = self._pool_size
        pool = self._alive(range(pool_n))
        random.shuffle(pool)
        # 健康度优先：失败计入 `_consecutive`，我们自己掐断的计入 `_slow`。
        pool.sort(key=lambda i: self._consecutive.get(i, 0) + self._slow.get(i, 0))
        plan = [(i, True) for i in pool]
        # 第二层模型池（AUX_FALLBACK_POOL_SIZE）：同一层里随机分担 + 健康度排序，
        # 试完再走后面的顺序兜底端点（如官方 DeepSeek）。不占第一层池的并发槽。
        fb_pool = self._alive(range(self._fallback_pool_start, self._fallback_pool_end))
        if fb_pool:
            random.shuffle(fb_pool)
            fb_pool.sort(key=lambda i: self._consecutive.get(i, 0) + self._slow.get(i, 0))
        plan += [(i, False) for i in fb_pool]
        plan += [(i, False) for i in self._alive(
            range(self._fallback_pool_end, len(self._layers)))]
        if plan:
            return plan
        # 全在冷却：照 `_pick` 的老规矩先探冷却最早到期的那一个（池内优先）。
        order = sorted(range(len(self._layers)),
                       key=lambda i: self._down_until.get(i, 0.0))
        for i in order:
            if i not in self._probing:
                return [(i, i < pool_n)]
        return [(order[-1], order[-1] < pool_n)]

    def _rank(self, i, active):
        # 耗时分档，避免毫秒级差异固定选中同一模型。冷启动先试未采样的模型。
        health = self._consecutive.get(i, 0) + self._slow.get(i, 0)
        return health, active, int(self._latency.get(i, 0) / 2)

    async def _call_backup(self, client, payload):
        # 站点故障时多个任务可能同时降级，备用请求同样受并发上限约束。
        model = payload["model"]
        await self._slots.acquire(lambda: [model], lambda m: m, lambda m, n: n,
                                  self._total_limit, self._model_limit)
        started = time.monotonic()
        try:
            return await client.chat.completions.create(**payload)
        finally:
            self._slots.release(model)
            aux_runtime.record_attempt(time.monotonic() - started)

    async def create(self, **kwargs):
        last_err = None
        last_was_capped = False
        t0 = time.monotonic()
        if self._randomized and self._pool_size:
            picked = self._pick_pool()
        else:
            picked = [(i, False) for i, _ in self._pick()]
            if self._randomized:
                random.shuffle(picked)      # 没有池/备用分界的旧随机模式
        # 池阶段与备用阶段各有独立预算（只有随机池启用；顺序链保持原来的 90s SDK 超时）。
        fallback_deadline = None
        pool_failed_printed = False
        for pos, (i, in_pool) in enumerate(picked):
            if in_pool:
                candidates = [idx for idx, pooled in picked[pos:] if pooled]
                # 等待期间其他请求可能已触发冷却。仅保留仍可用的层；
                # 全部冷却时沿用原有的单次探测逻辑。
                def available():
                    return self._alive(candidates) or [
                        j for j in candidates if j not in self._probing][:1]

                i = await self._slots.acquire(
                    available, lambda j: self._layers[j][1], self._rank,
                    self._total_limit, self._model_limit)
                chosen = picked.index((i, True), pos)
                picked[pos], picked[chosen] = picked[chosen], picked[pos]
                started = time.monotonic()
            (
                client,
                model,
                label,
                extra,
            ) = self._layers[i]
            attempt_timeout = None
            if self._randomized:
                if in_pool:
                    attempt_timeout = self._pool_budget
                else:
                    if fallback_deadline is None:
                        fallback_deadline = time.monotonic() + self._fallback_budget
                        if self._pool_size and not pool_failed_printed:
                            pool_failed_printed = True
                            print(f"[模型池] 池内 {self._pool_size} 个模型均未成功"
                                  f"（或仍在冷却），切到备用端点"
                                  f"（独立 {self._fallback_budget:.0f}s 预算）")
                    remaining = fallback_deadline - time.monotonic()
                    left = sum(1 for _, p in picked[pos:] if not p) or 1
                    if remaining <= 0:
                        break
                    attempt_timeout = remaining / left
            # 这一层已打开/等待半开探测：登记为"探测中"，防止并发请求同时撞它
            probing = (i in self._probe_pending
                       or time.monotonic() < self._down_until.get(i, 0.0))
            if probing:
                self._probing.add(i)
            try:
                # ⚠️ `model is None` = **别动调用方传进来的模型名**（第 1 层就是这么标的）。
                # 踩坑（2026-10-14 当场撞到）：写成 `{**kwargs, "model": model}` 会把调用方的
                # 模型名覆盖成 None → 上游收到 `model=null` → 400 invalid_request_error，
                # 而那条错误会被当成"主模型挂了"，白白降级。
                payload = kwargs if model is None else {**kwargs, "model": model}
                payload = _drop_model_params(payload, payload.get("model"))
                if self._vision_pool:
                    # 清掉调用方按旧 VISION_MODEL 填入的参数，按实际选中的模型重新取值。
                    payload.pop("extra_body", None)
                    payload.pop("reasoning_effort", None)
                    payload.update(VISION_EXTRA_PARAMS.get(model, {}))
                elif in_pool and model == "minimaxai/minimax-m3.1-flash":
                    # 中转站对默认关闭思考参数返回 get_channel_failed。
                    if payload.get("reasoning_effort") == "none":
                        payload.pop("reasoning_effort")
                    body = payload.get("extra_body") or {}
                    if body.get("thinking") == {"type": "disabled"}:
                        payload["extra_body"] = {k: v for k, v in body.items() if k != "thinking"}
                        if not payload["extra_body"]:
                            payload.pop("extra_body")
                if extra:
                    # 这一层自己的参数（见 `constants.MODEL_EXTRA_PARAMS`）——**按层**盖，
                    # 不动别的层：换个模型可能就换一套"关思考"的写法。
                    payload = {**payload, "extra_body": {**(payload.get("extra_body") or {}), **extra}}
                if self._randomized:
                    try:
                        request = (self._call_backup(client, payload)
                                   if self._pool_size and not in_pool
                                   else client.chat.completions.create(**payload))
                        resp = await asyncio.wait_for(request, attempt_timeout)
                    except asyncio.TimeoutError as e:
                        # **我们自己掐断的**（SDK 超时是 APITimeoutError，走下面的分支）：
                        # 只说明"这轮没等到"，不是线路挂了 → 只影响下次排序，不下线。
                        last_err = e
                        last_was_capped = True
                        self._record_capped(i)
                        has_next = pos < len(picked) - 1
                        if has_next:
                            nxt = "本轮切到下一层"
                        elif len(self._layers) > 1:
                            nxt = "本轮没有可再试的层（其余在冷却）"
                        else:
                            nxt = "没有下一层了"
                        print(f"⚠️ 模型 {label} 超时"
                              f"（本轮预算 {attempt_timeout:.1f}s 内没等到）→ {nxt}")
                        continue
                else:
                    resp = await client.chat.completions.create(**payload)
                # ⚠️ **HTTP 成功 ≠ 拿到能用的响应**（2026-10-14 真实撞到）：
                # 上游偶发返回 `choices` 为空/null 的"200 响应"，链以前只认异常、把它当成功返回，
                # 于是下游 `extract_chat_content` 才发现形状不对——**那时已经在链外了，不会再降级**，
                # 整轮就掉进 "小满现在不在哦~"。现在形状不对也当这一层失败，继续往下试。
                reason = _bad_shape_reason(resp)
                if reason:
                    opened = self._record_failure(i, None, shape=True)
                    if pos < len(picked) - 1:
                        print(f"⚠️ 模型 {label} 返回异常（{reason}）→ "
                              f"本轮切到下一层{'（该层已下线）' if opened else '（该层暂不下线）'}")
                        continue
                    # 最后一层形状不对也照原样返回，让调用方报一句能看懂的错
                else:
                    self._record_success(i)
                    if in_pool:
                        elapsed = time.monotonic() - started
                        self._latency[i] = 0.7 * self._latency.get(i, elapsed) + 0.3 * elapsed
                _SERVED_BY.set(label)                  # 记下"这轮是谁答的"（日志/账本都要用）
                _LATENCY.set((id(resp), round((time.monotonic() - t0) * 1000)))
                if not self._randomized and i != self._last_i:
                    # 降级和**回升**都报一句——不然"回到 gemini 了"在日志里看不出来
                    print(f"[模型] {'降级到' if i > self._last_i else '回到'}第 {i + 1} 层：{label}")
                    self._last_i = i
                return resp
            except Exception as e:
                last_err = e
                last_was_capped = False
                # 失败只记一次；达到阈值才真正打开这一层（一次抖动不再下线一分钟）。
                # 本轮仍然立刻试下一层——否则这一轮就没回复了。
                opened = self._record_failure(i, e)
                # 仅连接建立失败或密钥失效才跳过共用客户端。读超时、渠道错误仍逐模型重试。
                unreachable = isinstance(e, APIConnectionError) and isinstance(
                    e.__cause__, (httpx.ConnectError, httpx.ConnectTimeout))
                if in_pool and (unreachable or isinstance(e, AuthenticationError)):
                    picked[pos + 1:] = [
                        (j, pooled) for j, pooled in picked[pos + 1:]
                        if not pooled or self._layers[j][0] is not client
                    ]
                    print("[模型池] 连接或鉴权失败，本轮跳过同一客户端的其他模型")
                has_next = pos < len(picked) - 1
                if has_next:
                    nxt = "本轮切到下一层" + ("（该层已下线）" if opened else "（该层暂不下线）")
                elif len(self._layers) > 1:
                    nxt = "本轮没有可再试的层（其余在冷却）"
                else:
                    nxt = "没有下一层了"
                if isinstance(e, (APITimeoutError, asyncio.TimeoutError)):
                    kind = "超时（等太久）"
                elif isinstance(e, RateLimitError):
                    kind = "限流（慢一点，不是坏了）"
                elif isinstance(e, APIConnectionError):
                    kind = "连不上（网络层，不是它坏了）"
                else:
                    kind = type(e).__name__
                print(f"⚠️ 模型 {label} 调用失败（{kind}: {str(e)[:60]}）→ {nxt}")
                continue
            finally:
                if in_pool:
                    self._slots.release(model)
                    aux_runtime.record_attempt(time.monotonic() - started)
                if probing:
                    self._probing.discard(i)
        if self._randomized and (last_err is None or last_was_capped
                                 or isinstance(last_err, asyncio.TimeoutError)):
            # 池 + 备用都只是"没等到"，给调用方一句能看懂的结论（老日志格式）
            raise asyncio.TimeoutError(self._timeout_message)
        raise last_err


class _ClientProxy:
    """把 AsyncOpenAI 包一层，**只拦 chat.completions.create**；其它属性（embeddings…）原样透传。"""

    def __init__(self, client, chain=None, *, randomized=False, **chain_kwargs):
        self._client = client
        self.chat = _ChatProxy(_ChainCompletions(
            chain or [(client, None, "主")], randomized=randomized, **chain_kwargs))

    def __getattr__(self, name):        # 没显式定义的一律透传（注意：只对"找不到的属性"生效）
        return getattr(self._client, name)


class _ChatProxy:
    def __init__(self, completions):
        self.completions = completions


# 最多认几个"另一个端点"（`FALLBACK1_*` / `FALLBACK2_*` / …）。
# 3 够用：实测的链是 **linkapi → krill → deepseek 官方**，三个不同端点。
_MAX_EXTRA_ENDPOINTS = 3
# 异构端点模型池最多认几项（`REPLY_POOL1_*` …）
_MAX_POOL_ENDPOINTS = 8


def _pool_endpoints(global_config, prefix):
    """读异构端点池：`{prefix}1_api_key/api_base/model`、`{prefix}2_*`…

    与 `_more_endpoints` 的区别：这些是**并列**的池内候选（不是顺序兜底），
    每一项各自建 client（端点/key 可以不同）；缺 key/model 的编号跳过。
    """
    out = []
    for i in range(1, _MAX_POOL_ENDPOINTS + 1):
        key = getattr(global_config, f"{prefix}{i}_api_key", None)
        model = getattr(global_config, f"{prefix}{i}_model", None)
        if not key or not model:
            continue
        base = getattr(global_config, f"{prefix}{i}_api_base", None) or DEEPSEEK_BASE_URL
        host = str(base).split("//")[-1].split("/")[0]
        out.append((key, base, model, f"{model}（{host}）"))
    return out


def _more_endpoints(global_config, prefix=""):
    """按顺序读出"另一个端点"那几层：`FALLBACK1_*`、`FALLBACK2_*`、…

    为什么要编号（2026-10-15）：链变成了**三个不同端点**（linkapi → krill → deepseek 官方），
    而原来只支持"主端点 + 一个备用端点"。**不带编号的 `FALLBACK_*` 仍当第 1 个读**，
    老配置不用改。

    prefix（2026-10-29）：辅助链用 `AUX_FALLBACK1_*` 一套，和主链互不干扰。
    """
    out = []
    for i in range(1, _MAX_EXTRA_ENDPOINTS + 1):
        key = getattr(global_config, f"{prefix}fallback{i}_api_key", None)
        if not key and i == 1:
            key = getattr(global_config, f"{prefix}fallback_api_key", None)      # 老写法：不带编号
        if not key:
            continue
        base = getattr(global_config, f"{prefix}fallback{i}_api_base", None) or (
            getattr(global_config, f"{prefix}fallback_api_base", None) if i == 1 else None)             or DEEPSEEK_BASE_URL
        model = getattr(global_config, f"{prefix}fallback{i}_model", None) or (
            getattr(global_config, f"{prefix}fallback_model", None) if i == 1 else None)             or DEFAULT_MODEL
        host = str(base).split("//")[-1].split("/")[0]
        out.append((key, base, model, f"{model}（{host}）"))
    return out


def _chain_layers(global_config, prefix=""):
    """拼出降级链：主模型 → 同端点的其它模型 → 一个一个"另一个端点"。

    为什么分两截：中转站上换模型只要改 model 名（同一个 client），而"换端点"要另建 client。
    端点可以有**好几个**（见 `_more_endpoints`），顺序就是 `FALLBACK1_*` → `FALLBACK2_*` → …

    prefix（2026-10-29）：`"aux_"` 时读的是 `AUX_API_*` / `AUX_FALLBACK*` 那一套，
    给辅助调用单独拼一条链（主链是 deepseek，辅助链是 gemini，分开才不互相影响）。
    """
    api_key = getattr(global_config, f"{prefix or 'openai_'}api_key", None) or "missing"
    api_base = getattr(global_config, f"{prefix or 'openai_'}api_base", DEEPSEEK_BASE_URL)
    if prefix == "reply_" and str(api_base).rstrip("/") == "https://u-ai.me/v1beta":
        from .gemini_native import GeminiNativeClient

        primary_client = GeminiNativeClient(api_base, api_key, timeout=LLM_TIMEOUT_SEC)
    else:
        primary_client = _mk_client(api_key, api_base)
    layers = [(primary_client, None, "")]      # model=None = 用调用方传进来的那个（= 那个模型的模型名）
    for m in str(getattr(global_config, f"{prefix or 'openai_'}llm_fallback_models", "") or "").split(","):
        m = m.strip()
        if m:
            layers.append((primary_client, m, m, MODEL_EXTRA_PARAMS.get(m)))
    for key, base, model, label in _more_endpoints(global_config, prefix):
        layers.append((_mk_client(key, base), model, label, MODEL_EXTRA_PARAMS.get(model)))
    # 给每层贴个好看的名字：主层用真实模型名，方便日志一眼看出"这轮是谁答的"
    if layers:
        client, m, label = layers[0]
        # 主层的名字从**传入的 global_config** 取，而不是 `_get_model_name()` 的全局 driver：
        # 这样测试能用自己的配置拼链，主层标签/参数也不会跟调用方的配置脱节。
        if prefix:
            name = getattr(global_config, f"{prefix}model", None) or ""
        else:
            name = getattr(global_config, "openai_model", None) or _get_model_name()
        if not label:
            host = str(getattr(global_config, f"{prefix or 'openai_'}api_base", "") or "").split("//")[-1].split("/")[0]
            label = f"{name}（{host}）" if host else (name or "主")
        layers[0] = (client, m, label, MODEL_EXTRA_PARAMS.get(name) if name else None)
    return layers


def _get_clients():
    """返回 (对话客户端, zhipu_client)，首次调用时创建。

    第一个客户端是 `_ClientProxy`——**它的 create() 会沿降级链自动换模型/换端点**
    （见 `_ChainCompletions`）。没配 `LLM_FALLBACK_MODELS`/`FALLBACK_*` 时行为与原来完全一样。
    """
    global _clients_cache
    _invalidate_clients_if_proxy_changed()
    if _clients_cache is not None:
        return _clients_cache

    _global_config = get_driver().config
    deepseek_api_key = getattr(_global_config, "openai_api_key", None)
    deepseek_api_base = getattr(_global_config, "openai_api_base", DEEPSEEK_BASE_URL)
    zhipu_api_key = getattr(_global_config, "zhipu_api_key", None)

    if not deepseek_api_key:
        raise ValueError("❌ 未检测到 OPENAI_API_KEY")
    if not zhipu_api_key:
        raise ValueError("❌ 未检测到 ZHIPU_API_KEY")

    _clients_cache = (
        _ClientProxy(_mk_client(deepseek_api_key, deepseek_api_base),
                     _chain_layers(_global_config)),
        _mk_client(zhipu_api_key, ZHIPU_BASE_URL),
    )
    return _clients_cache


# ==================== 辅助链（2026-10-29） ====================
# 为什么要两条链：主回复和辅助调用的**经济结构完全不同**。
# 主回复每次 ~3000 token、且固定前缀大，deepseek 的自动缓存能命中 84%，比 gemini 还便宜；
# 辅助调用短、前缀多变化，缓存只有 17~72%，deepseek 的输出价（4 倍）开始吃亏。
# 实测（docs 里记着 2026-10-29 的账）：主回复走 deepseek、辅助走低价模型时
# 一周 43.5M 积分（免费额度 50M），全 deepseek 要 59.8M，超额度 20%。
#
# 分流规则（用户 2026-10-29 定，按"缓存命中率 × 输出长度"算出来）：
#   主链（deepseek）：主回复、行为分类（缓存 89%）、记忆提取（78%）、表情包（85%）
#   辅助链（GLM-5.3-Flash）：其余全部（话题探测/接话门/群聊归纳/直播记忆判/自述转述/看图/…）
_aux_clients_cache = None


def aux_enabled() -> bool:
    """有没有单独配辅助链（`AUX_API_KEY`）。没配就所有调用共用主链，行为与以前一模一样。

    `AUX_CHAIN=0` 是总开关（单测在 conftest 里就关掉它，否则会真的打外部 API）。
    """
    if get_flag("AUX_CHAIN", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    try:
        return bool(getattr(get_driver().config, "aux_api_key", None))
    except Exception:
        return False


def _pool_models(raw):
    names = list(dict.fromkeys(m.strip() for m in raw.split(",") if m.strip()))
    if raw and not names:
        raise ValueError("AUX_MODEL_POOL 需要至少一个模型")
    return names


def _get_aux_clients():
    """辅助链的 (对话客户端, zhipu_client)。没配 `AUX_*` 时**直接返回主链**。"""
    global _aux_clients_cache
    _invalidate_clients_if_proxy_changed()
    if _aux_clients_cache is not None:
        return _aux_clients_cache
    if not aux_enabled():
        return _get_clients()
    _global_config = get_driver().config
    zhipu_api_key = getattr(_global_config, "zhipu_api_key", None)
    if not zhipu_api_key:
        raise ValueError("❌ 未检测到 ZHIPU_API_KEY")
    # 配置池时只使用显式列出的模型，**池后**追加 AUX_FALLBACK1/2（2026-12-13 用户定）。
    raw = getattr(_global_config, "aux_model_pool", "") or ""
    names = _pool_models(raw)
    fallback_budget = _budget_sec("AUX_FALLBACK_BUDGET_SEC", _AUX_FALLBACK_BUDGET_SEC)
    if names:
        client = _mk_client(_global_config.aux_api_key, _global_config.aux_api_base)
        layers = [(client, m, m, MODEL_EXTRA_PARAMS.get(m)) for m in names]
        # 池之后接备用端点：池全挂（或池内都在冷却）时还有 gemini → 官方 DeepSeek 兜底。
        # 这一段在 `_ChainCompletions` 里走**独立预算**，不会被池阶段用掉。
        if fallback_budget > 0:
            for key, base, model, label in _more_endpoints(_global_config, "aux_"):
                layers.append((_mk_client(key, base), model, label, MODEL_EXTRA_PARAMS.get(model)))
    else:
        layers = _chain_layers(_global_config, prefix="aux_")
    _aux_clients_cache = (
        _ClientProxy(
            layers[0][0], layers,
            randomized=bool(names),
            pool_size=len(names) if names else 0,
            # 预算每次建客户端时读一次（改 .env.prod 后重启生效）
            pool_budget=_budget_sec("AUX_POOL_BUDGET_SEC", _AUX_POOL_BUDGET_SEC),
            fallback_budget=fallback_budget,
            fallback_pool_size=int(_budget_sec("AUX_FALLBACK_POOL_SIZE", 0)),
        ),
        _mk_client(zhipu_api_key, ZHIPU_BASE_URL),
    )
    return _aux_clients_cache


def aux_clients_or(fallback):
    """辅助调用这次该用哪套客户端。

    `fallback` 传**调用方模块自己的 `_get_clients`**：没配 `AUX_*` 时走它，
    这样单测 monkeypatch 的仍是那个名字，测试的注入方式一行都不用改。
    """
    if aux_enabled() and get_config("aux_model_pool"):
        return _get_aux_clients()
    try:
        if aux_enabled():
            return _get_aux_clients()
    except Exception:
        pass
    return fallback()


def aux_model(main_model: str) -> str:
    """辅助调用该用的模型名；没配 `AUX_*` 时沿用主模型名（= 老行为）。"""
    try:
        if aux_enabled():
            return getattr(get_driver().config, "aux_model", None) or main_model
    except Exception:
        pass
    return main_model


# ==================== 主回复专用链（2026-11-14） ====================
# 为什么要第三条链：主回复和内部短调用的模型需求不同。
#   · 主回复：用户直接看到，最看重"别把规则/旁白写进正文"和人设稳定；
#   · 内部调用（行为分类/记忆提取/表情包/事件判定）：要的是稳定 JSON，agnes 够用且便宜。
# 只改 `OPENAI_*` 会把这两类一起换掉，所以单独给主回复一条链；没配 `REPLY_API_KEY`
# 时**直接回退主链**，行为和以前完全一样。
_reply_clients_cache = None


def reply_enabled() -> bool:
    try:
        cfg = get_driver().config
        return bool(getattr(cfg, "reply_api_key", None)
                    or _pool_endpoints(cfg, "reply_pool"))
    except Exception:
        return False


def _reply_pool_layers(global_config):
    layers = []
    for key, base, model, label in _pool_endpoints(global_config, "reply_pool"):
        layers.append((_mk_client(key, base), model, label, MODEL_EXTRA_PARAMS.get(model)))
    return layers


def _get_reply_clients():
    """主回复专用 (对话客户端, zhipu_client)；没配 `REPLY_*` 时回退主链。

    配了 `REPLY_POOL1_*`… 时走**模型池**：池内候选每次随机/按健康度排序挑，
    池全挂或冷却后按顺序走 `REPLY_FALLBACK*`（与辅助模型池同一套机制）。
    没配池时保持原来的顺序链。
    """
    global _reply_clients_cache
    _invalidate_clients_if_proxy_changed()
    if _reply_clients_cache is not None:
        return _reply_clients_cache
    if not reply_enabled():
        _reply_clients_cache = _get_clients()
        return _reply_clients_cache
    _global_config = get_driver().config
    zhipu_api_key = getattr(_global_config, "zhipu_api_key", None)
    pool_layers = _reply_pool_layers(_global_config)
    if pool_layers:
        layers = list(pool_layers)
        for key, base, model, label in _more_endpoints(_global_config, "reply_"):
            layers.append((_mk_client(key, base), model, label, MODEL_EXTRA_PARAMS.get(model)))
        proxy = _ClientProxy(
            layers[0][0], layers,
            randomized=True,
            pool_size=len(pool_layers),
            pool_budget=_budget_sec("REPLY_POOL_BUDGET_SEC", _REPLY_POOL_BUDGET_SEC),
            fallback_budget=_budget_sec("REPLY_FALLBACK_BUDGET_SEC", _REPLY_FALLBACK_BUDGET_SEC),
            total_limit=_budget_sec("REPLY_MAX_CONCURRENCY", 4),
            model_limit=_budget_sec("REPLY_MODEL_MAX_CONCURRENCY", 2),
            slots=_reply_pool_slots,
            timeout_message="主回复模型池超时",
        )
    else:
        layers = _chain_layers(_global_config, prefix="reply_")
        proxy = _ClientProxy(layers[0][0], layers)
    _reply_clients_cache = (
        proxy,
        _mk_client(zhipu_api_key, ZHIPU_BASE_URL) if zhipu_api_key else None,
    )
    return _reply_clients_cache


def _get_reply_model() -> str:
    """主回复该用的模型名；没配 `REPLY_MODEL` 时沿用主模型名。"""
    try:
        return getattr(get_driver().config, "reply_model", None) or _get_model_name()
    except Exception:
        return _get_model_name()


_understanding_clients_cache = None


def _get_understanding_clients():
    """理解前置专用链：GLM 优先，超时/失败降级到主回复链的 deepseek；
    专用链全挂后再借用辅助链第二层模型池（AUX_FALLBACK_POOL_SIZE），池后接顺序兜底端点。

    独立于主链/辅助链/回复链：只影响 U，不改其他调用的模型和兜底。
    可用环境变量覆盖：
      UNDERSTANDING_MODEL / UNDERSTANDING_API_KEY / UNDERSTANDING_API_BASE
      UNDERSTANDING_FALLBACK_MODEL / UNDERSTANDING_FALLBACK_API_KEY / UNDERSTANDING_FALLBACK_API_BASE
      UNDERSTANDING_PRIMARY_TIMEOUT_SEC（GLM 单次等待上限，默认 45 秒）
    """
    global _understanding_clients_cache
    _invalidate_clients_if_proxy_changed()
    if _understanding_clients_cache is not None:
        return _understanding_clients_cache
    cfg = get_driver().config
    primary_key = (getattr(cfg, "understanding_api_key", None)
                   or getattr(cfg, "openai_api_key", None) or "missing")
    primary_base = (getattr(cfg, "understanding_api_base", None)
                    or getattr(cfg, "openai_api_base", None) or DEEPSEEK_BASE_URL)
    primary_model = (getattr(cfg, "understanding_model", None)
                     or getattr(cfg, "openai_model", None) or "z-ai/glm-5.3-flash")
    try:
        primary_timeout = float(getattr(cfg, "understanding_primary_timeout_sec", None) or 45.0)
    except (TypeError, ValueError):
        primary_timeout = 45.0
    layers = [(_mk_client(primary_key, primary_base, timeout=primary_timeout),
               primary_model, primary_model, MODEL_EXTRA_PARAMS.get(primary_model))]
    fallback_key = (getattr(cfg, "understanding_fallback_api_key", None)
                    or getattr(cfg, "reply_api_key", None) or primary_key)
    fallback_base = (getattr(cfg, "understanding_fallback_api_base", None)
                     or getattr(cfg, "reply_api_base", None) or primary_base)
    fallback_model = (getattr(cfg, "understanding_fallback_model", None)
                      or getattr(cfg, "reply_model", None) or "deepseek-v4.1-flash")
    if fallback_model and fallback_model != primary_model:
        layers.append((_mk_client(fallback_key, fallback_base),
                       fallback_model, fallback_model, MODEL_EXTRA_PARAMS.get(fallback_model)))
    # 借用辅助链的第二层模型池（AUX_FALLBACK_POOL_SIZE + AUX_FALLBACK1/2…）：
    # 先走完 GLM → deepseek 专用链，专用链全挂了再进这个共享池，最后才到池后的顺序兜底。
    shared_start = len(layers)
    shared_pool_size = 0
    try:
        shared_pool_size = max(0, int(_budget_sec("AUX_FALLBACK_POOL_SIZE", 0)))
    except Exception:
        shared_pool_size = 0
    if shared_pool_size > 0:
        shared = _more_endpoints(cfg, "aux_")
        if shared:
            shared_pool_size = min(shared_pool_size, len(shared))
            for key, base, model, label in shared:
                layers.append((_mk_client(key, base), model, label,
                               MODEL_EXTRA_PARAMS.get(model)))
        else:
            shared_pool_size = 0
    _understanding_clients_cache = _ClientProxy(
        layers[0][0], layers, fallback_pool_start=shared_start,
        fallback_pool_size=shared_pool_size)
    return _understanding_clients_cache


def parse_json_block(content: str):
    """把 LLM 返回的 JSON 正文解析成对象（自动剥 ``` 围栏 + json 语言标签）。

    踩坑：模型常返回 ```json\\n{...}\\n```，只取 ``` 之间那段的话，
    剩下的 `json\\n{...}` 会让 json.loads 直接失败——**语言标签要一起剥**。

    解析不了就抛 json.JSONDecodeError（各判官的调用方本来就都有 try/except 兜底）。
    """
    text = (content or "").strip()
    if "```" in text:
        parts = text.split("```")
        if len(parts) >= 2:
            text = parts[1].strip()
    if text[:4].lower() == "json":
        text = text[4:].strip()
    return json.loads(text)


def log_cache_usage(resp, tag: str, *, served_by: str | None = None) -> None:
    """打一行 DeepSeek 缓存用量（命中/未命中/命中率 + 输出），并把这次调用记进账本。

    为什么要它（2026-10-09）：缓存命中是**按前缀**算的，只有打出来才能看见——
    "感觉命中低"没法排查。实测教训：提示词里**变量放前面**会让后面整段静态正文
    永远不命中（同一条判据实测 0% vs 68%），而这种问题在日志里一眼就能看出来。

    上游不返回这两个字段时静默跳过打印（不同模型/网关不一定有）——但**记账照记**
    （prompt/输出 是标准字段，分账不依赖缓存字段）。
    """
    resp_id, ms = _LATENCY.get()
    if resp_id == id(resp):
        print(f"[性能] {tag} {served_by or _SERVED_BY.get() or getattr(resp, 'model', '')} {ms/1000:.2f}s")
    u = getattr(resp, "usage", None)
    if u is None:
        return
    _record_usage(tag, resp, served_by=served_by)  # 记账先做，不依赖缓存字段。
    pt = getattr(u, "prompt_tokens", 0) or 0
    out = getattr(u, "completion_tokens", 0) or 0
    # ⚠️ **缓存字段两套写法都要认**（2026-10-14 换模型后才撞到）：
    #   · DeepSeek 直接在 usage 上给 `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens`；
    #   · OpenAI / Gemini 那套把它们藏在 `prompt_tokens_details.cached_tokens` 里。
    #   以前取不到就 `return`——于是换成 luna 之后**这行一个字都不打**，日志上看着像没在跑。
    hit = getattr(u, "prompt_cache_hit_tokens", None)
    if hit is None:
        details = getattr(u, "prompt_tokens_details", None)
        hit = getattr(details, "cached_tokens", None) if details is not None else None
    miss = getattr(u, "prompt_cache_miss_tokens", None)
    if miss is None:
        miss = max(pt - (hit or 0), 0) if hit is not None else "?"
    rate = f"{hit / max(pt, 1):.0%}" if hit is not None else "—"
    route = _ROUTE.get()
    # **这轮是谁答的**：降级链跑起来之后，"用的是哪一层"是排查的第一信息
    # （取响应回显的名字——那才是真正干活的模型，不是我们请求时写的那个）。
    model = str(getattr(resp, "model", "") or "")
    # **优先打整条层标签**（带端点）——光有模型名的话，三个端点挂着同名模型时分不出来。
    # 没有链信息时（单测里直接调）退回模型名。
    who = served_by or _SERVED_BY.get() or model
    print(f"[缓存] {tag}{'·' + route if route else ''}{f' [{who}]' if who else ''}: "
          f"prompt={pt} 命中={hit if hit is not None else '—'} 未命中={miss} ({rate}) 输出={out}")


# ==================== LLM 用量分账（2026-10-13） ====================
# **为什么要它**：用户要量清"群聊到底占多少花费"（bot 10-12 单日 ¥8.43，假设是群聊读
# 全群发言占了大头）。stdout 那行 `[缓存] …` 看完就滚没了，而且**不带输出 token、
# 也分不出私聊/群聊**——聚合不出"哪条路贵"。所以每次调用追加一行 JSONL 落到
# `data/llm_usage.jsonl`（data/ 不入库），聚合看 `scripts/llm_cost.py`。
#
# 记账**不改变任何行为**：写失败静默，缺字段按 0 算。
USAGE_LOG_FILE = PROJECT_ROOT / "data" / "llm_usage.jsonl"

# 当前这条链路属于哪条通道。由**入口**设置（chat_window._flush / proactive）。
# 用 contextvar 而不是加参数：调用点有 12 处（routing/corpus_judge/memory_v2/session_memory…），
# 挨个加参数等于把"记账"这个横切关注点捅进每个人格模块。
# asyncio.create_task 会**复制**当前 context，所以 handle_chat 里起的记忆提取任务也带得上。
_ROUTE = contextvars.ContextVar("hzm_llm_route", default="")


def set_llm_route(route: str) -> None:
    """标记"接下来这条链路的 LLM 调用算在哪条通道上"（私/群/主动）。"""
    _ROUTE.set(route)


def get_llm_route() -> str:
    """当前链路通道（私/群/主动；离线脚本未设置时为空串）。"""
    return _ROUTE.get()


def usage_log_enabled() -> bool:
    """环境变量 LLM_USAGE=0 可关掉记账（缺省开，和 CHATLOG 一个约定）。"""
    return os.environ.get("LLM_USAGE", "1") != "0"


def _cache_hit(u):
    """这次调用的缓存命中量——**两套写法都认**（DeepSeek 直给 / OpenAI·Gemini 藏在 details 里）。"""
    hit = getattr(u, "prompt_cache_hit_tokens", None)
    if hit is not None:
        return hit
    details = getattr(u, "prompt_tokens_details", None)
    return getattr(details, "cached_tokens", None) if details is not None else None


def _record_usage(tag: str, resp, *, served_by: str | None = None) -> None:
    """把一次调用的用量追加进账本。**失败静默**——记账绝不能影响聊天。

    `model` 取**响应自己回显的名字**（不是 `_get_model_name()`）——降级链跑起来之后，
    这次调用可能走的不是主模型，记成主模型会让账本对不上。
    """
    if not usage_log_enabled():
        return
    u = getattr(resp, "usage", None)
    if u is None:
        return
    try:
        rec = {
            "t": time.time(),
            "tag": tag,
            "route": _ROUTE.get(),
            "model": str(getattr(resp, "model", "") or _get_model_name()),
            # 哪一层答的（带端点）。**model 分不出同名不同价的两个站**，靠这个分。
            "layer": served_by or _SERVED_BY.get(),
            "prompt": int(getattr(u, "prompt_tokens", 0) or 0),
            "hit": int(_cache_hit(u) or 0),
            "miss": int(getattr(u, "prompt_cache_miss_tokens", 0) or 0),
            "output": int(getattr(u, "completion_tokens", 0) or 0),
        }
        resp_id, ms = _LATENCY.get()
        if resp_id == id(resp):
            rec["ms"] = ms                     # 走降级链的调用才有；没有就不写，老账本照样能读
        USAGE_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(USAGE_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass


_UPSTREAM_ERROR_TEXT_RE = re.compile(
    r"(?:The prompt could not be submitted|Generative AI Prohibited Use policy"
    r"|send feedback\]\(https://ai\.google\.dev|upstream request failed|Error code:\s*\d{3})",
    re.IGNORECASE,
)


def extract_chat_content(resp) -> str:
    """从 chat completion 响应里安全取正文；取不到就抛一个**看得懂**的错误。

    为什么必须有这个：7 个调用点以前都直接写 `resp.choices[0].message.content.strip()`，
    而这只在"响应形状永远正确"时才成立。实测踩过：上游偶发返回 `choices: null`，
    三个调用点**同时**报 `'NoneType' object is not subscriptable`——看不出是哪个环节、
    也看不出是上游形状问题，只能一行行猜。这里把三种坏形状统一翻译成人话。

    顺带挡一个**静默**的坑（更危险，因为它不报错）：
    DeepSeek 部分模型（如 `deepseek-flash`）**默认开思考模式**，推理内容会先吃掉
    max_tokens，于是 `content` 是**空串**、`finish_reason=length`。以前这种情况会
    静默返回 ""，调用方当"这次没结果"处理——**功能悄悄失灵，日志上什么都看不到**。
    所以空正文也抛错（调用方本来都有 try/except，行为不变，只是能看见了）。
    """
    choices = getattr(resp, "choices", None)
    if not choices:
        raise RuntimeError("LLM 响应没有 choices（上游返回了异常形状？）")
    choice = choices[0]
    content = getattr(getattr(choice, "message", None), "content", None)
    finish = getattr(choice, "finish_reason", "?")
    if content is None:
        raise RuntimeError(f"LLM 响应 content 为 None（finish_reason={finish}）")
    text = strip_reasoning_prefix(content)
    if _UPSTREAM_ERROR_TEXT_RE.search(text):
        raise RuntimeError("LLM 响应正文是上游报错/拦截文本")
    if not text:
        if content.strip():
            raise RuntimeError(f"LLM 响应思考标记后无可用正文（finish_reason={finish}）")
        reasoning = getattr(getattr(choice, "message", None), "reasoning_content", None) or ""
        raise RuntimeError(
            f"LLM 响应正文为空（finish_reason={finish}，思考内容 {len(reasoning)} 字）"
            f"——多半是思考模式吃光了 max_tokens；该模型不支持禁用思考时要把额度调大")
    return text


def _get_model_name() -> str:
    """解析对话模型名：优先 config.openai_model，回退到 DEFAULT_MODEL。"""
    try:
        return getattr(get_driver().config, "openai_model", None) or DEFAULT_MODEL
    except Exception:
        return DEFAULT_MODEL


def get_weather_base_url() -> str:
    """和风 API Host：每个控制台项目有专属域名，需在控制台查看并配置 WEATHER_BASE_URL。"""
    return get_config("weather_base_url", WEATHER_BASE_URL)


def get_weather_city() -> str:
    return get_config("weather_city", "")


def get_weather_key() -> str:
    return get_config("weather_key", "")


def get_vision_model() -> str:
    return get_config("vision_model", VISION_MODEL)


_vision_client_cache = None


def vision_pool_enabled():
    return get_flag("VISION_USE_AUX_POOL").strip().lower() in ("1", "true", "yes", "on")


def vision_pool_budget():
    return _budget_sec("VISION_POOL_BUDGET_SEC", _AUX_POOL_BUDGET_SEC)


def _vision_pool_names():
    """视觉池名单：优先 `VISION_MODEL_POOL`（需多模态），没配时沿用 `AUX_MODEL_POOL`。

    为什么要能拆开（2026-12-23）：辅助池会混入纯文本模型（如 glm-5.3-flash 图片请求会挂死），
    视觉共用同一名单会抽到它们。
    """
    raw = get_config("vision_model_pool") or get_config("aux_model_pool", "")
    return _pool_models(str(raw or ""))


def _vision_backup():
    """只允许显式开启的 Gemini 备用端点接收图片。"""
    if get_flag("VISION_FALLBACK_TO_GEMINI").strip().lower() not in ("1", "true", "yes", "on"):
        return None
    aux_budget = _budget_sec("AUX_FALLBACK_BUDGET_SEC", _AUX_FALLBACK_BUDGET_SEC)
    # 视觉备用沿用文本备用总预算的开关，但默认只等 30s（AUX 备用段扩容到 90s 不应拖长识图）
    budget = min(aux_budget, _budget_sec("VISION_FALLBACK_BUDGET_SEC", 30.0)) if aux_budget > 0 else 0.0
    model = get_config("aux_fallback1_model", "")
    key = get_config("aux_fallback1_api_key")
    base = get_config("aux_fallback1_api_base")
    if budget > 0 and model.startswith("gemini-") and key and base:
        return key, base, model, budget
    return None


def vision_pool_total_budget():
    backup = _vision_backup()
    return vision_pool_budget() * len(_vision_pool_names()) + (
        backup[3] if backup else 0)


def get_vision_client():
    """视觉模型客户端——**不走主对话的降级链**。

    为什么单建（2026-10-18 换 gemini 视觉时定）：主 client 的链末尾是 deepseek 官方，
    它**不接受 image_url 内容块**——主线路一抖，图片请求会落到不支持的模型上，
    整次视觉调用白给。视觉要的是一条确定的线路，所以按模型家族直接选 key/base：
    - `glm-*` → 智谱（老配置不用改）
    - 其它（gemini…）→ **辅助链的端点**（`AUX_*`；没配辅助链才退回主端点）
    想单独指定就配 `VISION_API_KEY` / `VISION_API_BASE`，优先级最高。

    ⚠️ **别默认跟主端点**（2026-10-30 真实翻车）：主链换成 apigoto 之后，视觉也跟着搬过去了，
    视觉按模型家族选端点：`glm-*` → 智谱，其它（gemini…）→ 辅助链。
    以后换主站也不会把视觉一起带走；VISION_API_KEY / VISION_API_BASE 可单独覆盖。
    """
    global _vision_client_cache
    _invalidate_clients_if_proxy_changed()
    if _vision_client_cache is not None:
        return _vision_client_cache
    # 共享名单与端点，视觉独立计时、独立记录健康度，仅向显式开启的 Gemini 备用端点发送图片。
    if vision_pool_enabled():
        names = _vision_pool_names()
        key, base = get_config("aux_api_key"), get_config("aux_api_base")
        if not names or not key or not base:
            raise ValueError("视觉池需要 AUX_MODEL_POOL、AUX_API_KEY 和 AUX_API_BASE")
        client = _mk_client(key, base, max_retries=0)
        layers = [(client, m, m) for m in names]
        backup = _vision_backup()
        if backup:
            key, base, model, budget = backup
            layers.append((_mk_client(key, base), model, model))
        _vision_client_cache = _ClientProxy(
            client, layers, randomized=True, pool_size=len(names),
            pool_budget=vision_pool_budget(), vision_pool=True,
            fallback_budget=budget if backup else 0)
        return _vision_client_cache
    model = get_vision_model()
    key = get_config("vision_api_key")
    base = get_config("vision_api_base")
    if not key:
        if model.startswith("glm"):
            key = get_config("zhipu_api_key")
            base = base or ZHIPU_BASE_URL
        else:
            if aux_enabled():
                key = get_config("aux_api_key")
                base = base or get_config("aux_api_base", DEEPSEEK_BASE_URL)
            else:
                key = get_config("openai_api_key")
                base = base or get_config("openai_api_base", DEEPSEEK_BASE_URL)
    if not key:
        raise ValueError("❌ 未检测到视觉模型 API key（VISION_API_KEY / OPENAI_API_KEY）")
    _vision_client_cache = _mk_client(key, base, max_retries=2)
    return _vision_client_cache


def get_bili_uid() -> str:
    return str(get_config("bili_uid", "") or "").strip()


def get_bili_sessdata() -> str:
    """B站登录 cookie SESSDATA（动态监控必需，可留空只监控开播）。"""
    return str(get_config("bili_sessdata", "") or "").strip()


def get_weibo_uid() -> str:
    """微博 UID（监控该账号的新微博）。留空关闭微博监听。"""
    return str(get_config("weibo_uid", "") or "").strip()


def get_weibo_cookie() -> str:
    """微博登录 Cookie（浏览器登录后复制的完整 Cookie，无登录会被风控挡 403/432）。"""
    return str(get_config("weibo_cookie", "") or "").strip()


def get_weibo_proxy() -> str:
    """微博请求固定出口（如 http://127.0.0.1:7897）；留空=强制直连。

    微博会把登录态和出口 IP 绑定：浏览器走 VPN、bot 直连，或 VPN 节点频繁切换，
    都会被判成异常会话而掉登录。这里显式指定，且 **trust_env=False**，
    避免系统里的 HTTP_PROXY/HTTPS_PROXY 在不知不觉中改变出口。
    """
    return str(get_config("weibo_proxy", "") or "").strip()


def get_notify_whitelist() -> list:
    raw = get_config("notify_friends_whitelist", "")
    if not raw:
        return []
    return [str(x).strip() for x in str(raw).replace("，", ",").split(",") if str(x).strip()]


def get_push_interval() -> int:
    try:
        return int(get_config("push_interval", PUSH_INTERVAL))
    except (TypeError, ValueError):
        return PUSH_INTERVAL


def get_bili_interval() -> int:
    """B站动态+直播轮询间隔（秒）；`BILI_INTERVAL` 可单独覆盖，不影响微博。"""
    try:
        return int(get_config("bili_interval", BILI_INTERVAL))
    except (TypeError, ValueError):
        return BILI_INTERVAL


def get_voice_enabled() -> bool:
    """语音总开关：voice_enabled=1/true/yes/on 才开。

    NoneBot 会把 .env 值当字符串读进来，"0" 会被 bool("0") 误判成 True，
    所以这里显式按字符串解析。默认关（GPT-SoVITS 通了再把 .env 改 1）。
    """
    return str(get_config("voice_enabled", "") or "").strip().lower() in ("1", "true", "yes", "on")
