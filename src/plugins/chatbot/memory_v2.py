"""Memory V2 shadow store.

This module deliberately does not affect live replies.  It validates typed LLM
extractions, consolidates evidence, persists a per-user shadow profile, and can
render the bounded context that *would* be injected after the shadow rollout is
approved.

Runtime data stays under ``user_memory/`` (gitignored).  Model output is treated
as untrusted input and must pass the allowlists below before it is stored.
"""
from __future__ import annotations

import hashlib
import json

from . import addressing, daily_memory, injection as inj, memory_grounding
from . import memory_lifecycle as lifecycle
import os
import re
import threading
from weakref import WeakSet
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from .constants import PROJECT_ROOT, THINKING_DISABLED
from .term_hints import terms_hint_block


DEFAULT_STATE_FILE = PROJECT_ROOT / "user_memory" / "memory_v2_shadow.json"
DEFAULT_AUDIT_FILE = PROJECT_ROOT / "user_memory" / "memory_v2_audit.jsonl"
# 每日记忆（第 20 块）跟长期记忆**同一次调用提取，但分开存**：它的寿命是"一天"，
# 塞进长期那份（268KB、无限增长）或会话那份（3 小时就清）都不合适。
# 存储实例在 `daily_memory` 里（读路径每轮也要用它，必须共用同一把锁）。

SCHEMA_VERSION = 2
MAX_SOURCE_CHARS = 240
MAX_VALUE_CHARS = 160
MAX_USER_ID_CHARS = 128
MAX_SESSION_ID_CHARS = 96

# 注入分段预算（字符）。偏好最大——它是针对这个人的适配，四层里优先级最高。
MAX_PREFERENCE_ITEMS = 6
PREFERENCE_BUDGET_CHARS = 360
COMMITMENT_BUDGET_CHARS = 220
# 承诺原有的期限档位。用户近况单独通过 lifecycle 处理。
_VALID_FOR_DAYS = {"3d": 3, "14d": 14, "90d": 90}
# 承诺的默认寿命（2026-10-18 用户定：加 TTL）。
# 为什么必须过期：承诺没有"完成"信号，旧代码里 active 永久有效——实测 27 条里
# 10 条已超过 7 天、16 条是"明天/今晚/一会儿"这种一次性措辞，会在几周后被当成
# "还没兑现的约定"注入。分三档：一次性 / 长期态度 / 普通承诺。
COMMITMENT_TTL_DAYS = 14
COMMITMENT_ONE_TIME_TTL_HOURS = 48
COMMITMENT_STANDING_TTL_DAYS = 90
_ONE_TIME_COMMITMENT_RE = re.compile(r"今天|今晚|一会儿|待会|等下|明天")
_STANDING_COMMITMENT_RE = re.compile(r"以后|天天|每天|每次|一直|长期")
# 这些 key 的事实**不管聊没聊到都带上**——名字/地点/时区/身份是"不矛盾的底线"。
# 换掉了原来那个对不上模型产出的旧名单（preferred_name/name/city）：
# 模型实际会产 location / timezone / identity 这些，旧名单等于没生效。
_ALWAYS_ON_FACT_KEYS = {
    "preferred_name", "name", "nickname", "nickname_called", "address_terms",
    "real_name", "online_name", "online_id", "location", "city",
    "timezone", "identity", "occupation", "background", "student_status", "hometown", "school_location",
}
# 上面那批里**天然只有一个值**的（名字/地点/时区/职业）——同一 key 的新值必须顶掉旧的。
# ⚠️ 不能直接用 `_ALWAYS_ON_FACT_KEYS` 当顶替名单：`identity` / `background` 会有多条
#    （"是学生" + "在澳洲留学"），顶替会真丢信息（踩过）。
# ⚠️ 也不能只靠 `temporal_scope == "current"` 判顶替：模型常把 `preferred_name` 标成
#    普通长期事实会累积，但首选称呼只保留当前值，避免重复注入。
_SINGLE_VALUED_FACT_KEYS = {
    "preferred_name", "name", "nickname", "location", "city", "timezone", "occupation",
}
# 名字类事实的代码闸门（2026-10-19）：模型会把"云子"（网络用语，嫌她不懂/很云）、
# "我是绿冻"（粉丝身份）、"用户希望被称呼为X"（整句）都当成 preferred_name。
# 名字必须是**用户明确要求她这样称呼**，且 value 本身像名字。
_NAME_KEYS = {"preferred_name", "name", "nickname", "nickname_called",
              "address_terms", "real_name", "online_name", "online_id"}
_NAME_VALUE_OK_RE = re.compile(r"^[一-鿿A-Za-z0-9_\-·、]{1,12}$")
_NAME_VALUE_BAD_WORDS = ("用户", "希望", "称呼", "自称", "或者", "不叫")
_NAME_QUOTES = "「」『』“”‘’\"'"
_NAME_CLAUSE = re.compile(r"[，,。！？!?；;\n]")
_NAME_CLAUSE_WITH_END = re.compile(r"[，,；;\n]|(?<=[。！？!?])")
_REAL_NAME_PREFIX = re.compile(r"^(?:(?:我(?:的)?(?:本名|真名|名字|真实姓名)|本名|真名|真实姓名)"
                               r"(?:是|叫|为)|我(?:以前|现在|原来)?叫)\s*")
_ONLINE_NAME_PREFIX = re.compile(r"^(?:我(?:的)?)?(?:网名|曾用网名|曾用名|ID|用户名|账号名)(?:是|叫|为)\s*", re.I)
_NAME_HISTORICAL = re.compile(r"^(?:以前我|我(?:以前|原来|从前))叫")
_NAME_HINT_PREFIX = re.compile(r"^(?:嗯+|哦+|对了|其实|好吧|那)\s*")
_NAME_SUFFIX = re.compile(r"\s*(?:就好|就行|即可|就可以(?:了)?|好了|就对了|也行|可以)?(?:吧|啦|啊|呢|嘛|吗|呀)?$")
_GENERIC_ADDRESS = r"(?:我的?)?(?:名字|昵称|外号)"
_ADDRESS_CUE = r"(?:叫叫|叫|喊喊|喊|称呼)"
_ADDRESS_MODIFIER = (
    r"以后|今后|平时|平常|这回|这次|本场|你|请|希望你|想让你|能不能|能|可不可以|可以|会不会|"
    r"(?:还)?愿不愿意|要|就|直接|偶尔|常常|经常|多多|多|少|不用|不要|别|只"
)
_USER_ADDRESS_CLAUSE = re.compile(
    rf"^(?:我)?(?:{_ADDRESS_MODIFIER})*{_ADDRESS_CUE}我(?:为)?\s*(?P<term>[^。！？!?]+)"
)
_USER_GENERIC_ADDRESS = re.compile(
    rf"^(?:(?:我想|希望|以后|今后|你|请|直接|多|少|别|不要|不用|平时|经常|偶尔))*"
    rf"(?:用我(?:的)?(?:名字|昵称|外号)(?:来)?{_ADDRESS_CUE}我|{_ADDRESS_CUE}{_GENERIC_ADDRESS})"
)
_ADDRESS_VALUE_PREFIX = re.compile(
    rf"^(?:他|用户)?(?:希望|要求|想让|希望灰泽满|灰泽满|今后|以后|本场|这次|每天|平时|"
    rf"多|少|别|不要|不用|直接|请|你|尽量|一直|经常|偶尔)*{_ADDRESS_CUE}(?:他|用户|我)(?:为)?\s*"
)
_ADDRESS_GENERIC_SUMMARY = re.compile(r"^(?:他|用户|我)?[^，,。！？!?]{0,30}(?:叫|喊|称呼)"
                                     r"(?:他|用户|我)?(?:的)?(?:几次)?(?:名字|昵称|外号)$")
_PARTNER_KEY = re.compile(
    r"^(?:relationship|family)_(?:mate|partner|spouse|boyfriend|girlfriend|wife|husband)(?:_[a-z0-9_]+)?$"
)
_PARTNER_ROLE = r"(?:男朋友|女朋友|伴侣|对象|配偶|丈夫|妻子|老婆|老公|爱人|男友|女友)"
_PARTNER_NAME = re.compile(
    rf"^我(?:的)?(?P<role>{_PARTNER_ROLE})(?:的)?(?:(?:名字|本名|外号|昵称)(?:是|叫|为)|名叫|叫)"
    rf"\s*(?P<name>[\w·.\-「」『』“”\"']{{1,28}})$"
)
_PARTNER_STATUS = re.compile(
    rf"^(?:我|他|用户)?(?:现在|目前|已经|刚)?(?P<state>没有|没|有|交了|谈了)"
    rf"(?:一个|位)?(?P<role>{_PARTNER_ROLE})(?:了)?$"
)
_PARTNER_ACTIVITY = re.compile(rf"^我(?:和|跟)(?:我(?:的)?)?{_PARTNER_ROLE}.*(?:在一起|结婚|领证|分手)")
# 她自己的名字/常见变体：**绝不能**被当成"用户的称呼/本名/网名"。
# 把角色别名与用户自身的姓名分开，避免角色反过来用自己的别名叫对方。
_HER_NAME_TOKENS = ("灰泽满", "灰泽", "泽满", "小满", "满姐", "满神", "灰宝", "hazel",
                    "满区", "灰灰", "灰老先生", "hzm")
_COMMON_HER_ADDRESSES = ("姐姐", "妈妈", *_HER_NAME_TOKENS)
_NICKNAME_TOKEN = re.compile(r"[\w.·-]{1,24}")
_NICKNAME_NAMING = r"(?:(?:叫|喊|称呼)(?:过)?你(?:为)?|管你叫)"
_NICKNAME_WHEN = r"(?:今天|这次|以后|以前|现在|之前|曾经|上次)"
_NICKNAME_USER_PREFIX = rf"(?:{_NICKNAME_WHEN})*(?:我)?(?:(?:{_NICKNAME_WHEN}|就|想|想要|要|可不可以|可以|能不能|能))*"
_NICKNAME_HER_ROLE = r"(?:灰泽满|小满|你|hzm)(?:来)?(?:当|做)我(?:的)?"
_NICKNAME_LIST_QUERY = re.compile(
    rf"(?:以前|之前|上次|平时|曾经|记得|叫过|喊过|常叫).*?(?:{_NICKNAME_NAMING}|叫过|喊过).*?(?:什么|啥|哪些)"
    rf"|(?:我|还记得).*?{_NICKNAME_NAMING}(?:什么|啥|哪些)"
)
_NICKNAME_FOLLOWUP = re.compile(r"^(?:那|所以)?你?(?:上次|之前|以前|刚才)?(?:有)?(?:答应|同意|拒绝)(?:了吗|过吗|了没|吗|了没有|了么)?[？?。！!]*$")
_NICKNAME_DECISION_QUERY = re.compile(r"(?:之前|以前|上次|刚才|你).*(?:答应|同意|拒绝|允许|接受|认可|承认)")
_NICKNAME_DECLINE = re.compile(r"(?:别|不许|不要|不准|不可以|不能|不同意|不答应|不让你)[^。！？；，、]{0,8}(?:叫|喊|称呼)")
_NICKNAME_ALLOW = re.compile(
    r"(?<![不没别])(?:可以|同意|答应|允许|准许|让你|准你)[^。！？；，、]{0,8}(?:叫|喊|称呼)"
    r"|(?:叫|喊)[^。！？；，、]{0,8}(?<![不没])可以"
)
_NICKNAME_TIME_LIMIT = re.compile(r"一次|一声|这次|这一次|这一回|这轮|今天|今晚|这回|暂时|现在")
_NICKNAME_SCOPE_LIMIT = re.compile(r"仅限|只限|只在|只能在|只准|只许|私聊|我们俩之间")
_NICKNAME_REPORTED_DECISION = re.compile(
    r"^(?!(?:我|灰泽满|小满|hzm)(?:刚才|刚刚|之前|刚|就)?(?:说|问|答复))"
    r"[\w]{1,16}?(?:说|问|答复)(?=$|[：:「『“\"\s]|(?:不)?(?:可以|能|同意|答应|别))",
    re.I,
)
_NICKNAME_REVERSED_DECISION = re.compile(
    rf"^(?:我|他|她)(?:也|{_NICKNAME_WHEN}|之后|刚才|从前|本来|想|要)*"
    r"(?:可以|能|不能|不可以|别)?(?:叫|喊|称呼)(?!我)"
    r"|(?:让|准)(?:我|他|她)(?:叫|喊|称呼)"
)
_NICKNAME_CORRECTION = re.compile(r"别记|不要记|忘掉|忘记|删除|撤回|从没|从未|没叫过|记错|叫错")
_MAX_NICKNAME_QUOTE = 90

_KINDS = {"fact", "interaction_preference", "commitment", "request"}
_ACTIONS = {"upsert", "retract"}
_TEMPORAL_SCOPES = {"past", "current", "future", "timeless"}
# 长期请求（request）：用户希望灰泽满以后怎么对待自己——频率/方式类诉求。
# 只收明确、长期的；一次性“现在抱抱我”不记。target 是有限的几种，不是按需求名穷举。
_REQUEST_TARGETS = {"address", "affection", "initiative", "tone", "general"}
_REQUEST_SCOPES = {"standing", "session"}
REQUEST_SESSION_TTL_HOURS = 3
# 每个维度都是"枚举值 → 行为句"，不存印象标签（黄金律第 2 条）。
# 七个枚举维度。self_reference 存具体名字，和 ritual 一样单独验证、渲染。
_PREFERENCE_VALUES = {
    "support_style": {"comfort", "problem_solving", "balanced"},
    "banter_tolerance": {"low", "light", "high"},
    "directness": {"gentle", "direct", "balanced"},
    "care_initiative": {"proactive", "reserved", "balanced"},
    "address_style": {"nickname", "plain", "casual"},
    "reply_length": {"short", "medium", "long"},
    "topic_preference": {"engage", "avoid"},
}
# 自由文本的相处方式键：值为「场景：内容」，适用于固定仪式和习惯。
# key 用 `ritual` 或 `ritual_<场景>`（如 ritual_goodnight）：每个场景一个槽，
# 同一场景的新值顶掉旧值，不同场景互不影响。
def _is_ritual_key(key: str) -> bool:
    return key == "ritual" or key.startswith("ritual_")
_SENSITIVE_KEYS = {
    "phone", "phone_number", "email", "exact_address", "home_address",
    "id_number", "identity_number", "bank_account", "finance_account",
    "medical_diagnosis", "health_diagnosis", "password", "credential",
}
_SENSITIVE_VALUE_PATTERNS = (
    re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"(?<!\d)\d{17}[\dXx](?!\d)"),
)
_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)(?:password|passwd|pwd|密码)\s*[:：=]?\s*\S+"
)
_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,47}$")

# 关于机器人自己（不是用户）的 fact 一律拒收。这类永远不改变她的回复，却是实测最顽固的
# 误记（用户贴更新日志 → fact/bot_version=V8.0；引用她的动态 → fact/identity=灰泽满自己是…）。
# 提示词已写进反例清单，这里再加一道确定性闸门（模型输出本就当不可信输入校验）。
_BOT_SELF_KEY_PREFIXES = ("bot", "hzm")
_BOT_SELF_KEYS = {"version", "changelog", "release_notes", "bot_info"}
_BOT_SELF_VALUE_SUBJECTS = ("灰泽满", "hzm", "机器人", "assistant")

# 「什么都能装」的栏目名。提取器提示词里明令禁止（"别用 `current_situation`/`past_experience`/
# `info` 这类装什么都行的通用键——通用键会让不同的事互相顶掉"），但实测它照用不误：
# 某用户攒了 **5 条 `fact/moment`**（分手／表白／求婚／亲一下各一条），四件不同的事挤在一个名字下。
# 坏的后果是**两头都坏**——既认不了亲（"同一件事"合不到一起，只会越加越多），也查不出来
# （要问"他表白那次"，翻 `moment` 出来五条，分不清哪条是哪条），还**占位置**
# （「相关用户事实」一次只带 4 条，五条 `moment` 能把位置占满）。
#
# ⚠️ **现在只记不拦**（2026-10-16）：命中就写进审计的 `generic_key` 标记，**条目照收**。
#    理由：退掉 ≠ 清理干净，退掉 = **这件事压根没被记住**——那五条 `moment` 里有一条是
#    "用户向灰泽满求婚"，退了她以后就完全不知道有这回事。我们要的是**逼它改个具体名字**，
#    不是**丢事**。所以先跑几天看命中率：如果它撞了黑名单会自己换个具体名字再写一遍，那就该真拦；
#    如果它宁可空手也不换，拦了就是纯丢东西、白搭。
#    要改成真拦：在 `_normalize_item` 里把末尾那行 `return normalized, "accepted"` 之前加一句
#    `if kind == "fact" and key in _GENERIC_FACT_KEYS: return None, "generic_key_blocked"`。
_GENERIC_FACT_KEYS = {
    # 空壳名：什么都能装，既认不了亲也查不出来
    "moment", "info", "information", "situation", "event", "events", "experience",
    "thing", "things", "stuff", "detail", "details", "note", "notes",
    "misc", "other", "general", "current_situation", "past_experience",
    # 光秃秃的类别名（本身就不止一件事的类别）——等于空壳。**`location`/`timezone`/
    # `preferred_name`/`occupation` 不在里面**：那几个天然只有一件事，一个词就够。
    # （2026-10-16 探针上出现的 `health=感冒了` —— 光写个 `health`，回头"腰疼"也写 `health`，
    #   两条就顶掉了，又是同一个坑。）
    "health", "family", "work", "relationship", "interest", "habit", "past_event",
}

# 相处方式的「键 → 行为句」表**在 persona/injection/03_1_profile/block.json 里**
# （2026-10-16 从这儿搬走的：它是注入文案，不该住在代码里）。取用见 injection.behavior_sentence。


# ⚠️ **变量一律放最后**（2026-10-10 修）：DeepSeek 缓存按**前缀**匹配——把 {observed_at} /
#    {current_summary} / 对话放到前面，会让**它后面的整段静态指令永远 miss**。原来第一个变量
#    在第 130 字（共 2630 字）→ 只有 5% 可缓存；跑几千次重建就攒出 400 万+ 未命中 token。
#    改成"指令在前、数据在后"后有 ~95% 可缓存（v1 的提取提示词一直是这个排法）。
MEMORY_V2_EXTRACT_PROMPT = """你是灰泽满私聊机器人的记忆候选提取器。你的输出不会直接成为事实，
还会经过代码校验和影子审计。只根据下面这一次真实对话提取，不要脑补。

【唯一的准入标准】
把这条信息抽出来，**会不会改变灰泽满下一次回复**？不会的，一律不记。

先分清本轮谁说了什么，再决定能否记。已有清单只供去重和定位撤回，灰泽满的猜测、追问和附和不能作用户证据。
梦境、条件、假设、引用、玩笑和反问中的内容不能当作现实，适用于 fact、daily 和 events。
一条候选只写一件有原文依据的事。真实安排和梦境或他人经历并列出现时，只写明确的本人安排，勿拼入其余内容。
“梦到飞机晚点”不代表用户要出行。“明天确实搬家，梦见丢了钥匙”只收搬家。
她猜用户在加班，用户说“你在说什么”，不记加班，也不推断长期语气偏好。
“只是梦，现实中没有这件事”若能唯一对应旧事实，撤回旧记录。勿把否定改写成另一个正面事实。

以下为各类记忆（情绪归会话记忆）：
1. fact：关于**用户本人**的、会影响回应的稳定事实——称呼/昵称、地域时区、身份（学生/社畜）、
   正在经历的大事（搬家/考试/生病）、明确喜好（"月饼一般，芒果味的可以"）。
   **必须是关于"用户本人"的**；讲灰泽满/机器人自己的内容一律不算 fact。
   · key 的写法：**先写类别，再写具体是哪件事**——`health_recent_cold`、`family_daughter_accident`、
     `relationship_confession`、`work_exam_failed`。本身就只有一件事的类别（名字/住地/时区/职业）
     用一个词就够：`preferred_name`、`location`、`timezone`、`occupation`。
     **类别只能从这张表里挑**：
        名字 `real_name` ／ 网名 `online_name` ／ 称呼 `address_terms`
        住地 `location` ／ 身份 `identity` ／ 健康 `health` ／ 家人 `family` ／ 工作学习 `work`
        关系 `relationship` ／ 喜好 `interest` ／ 习惯 `habit` ／ 过往事件 `past_event`
   · **习惯类（`habit_*`）要把「频率 + 原因」一起写进去**：不是"早上要跑步"，
     而是"每天早上要去跑早操（学校要求）"。（2026-10-17 实测：只记了前者的半截，
     她连着几天都在问"你起这么早干嘛去"——用户已经说过好几遍是学校要求的。）
   · ⚠️ **同一活动有多个频率时必须分开记**：不要把它们合成一条。
     虚构示例：每天晨读、每周三次阅读会要记录为两个活动。
   · **习惯类还要填一个 `habit` 对象**（只填在 habit_* 上，其它 fact 不要填）：
     `type`：`routine`＝作息/日程（起床、上课、跑步）；`interaction`＝他和你的互动习惯
       （表情包撒娇、情话、念诗、睡前摸摸）。**不要把所有习惯都叫 routine。**
     `cadence`：`daily`（每天）/`weekly`（每周）/`monthly`（每月）/`regular`（经常、平时）/
       `once`（今晚、明天、这次——**一次性计划不是固定习惯**）/`unknown`。
     `period`：`morning`/`noon`/`afternoon`/`evening`/`night`/`any`/`unknown`。
       只有**作息类且每天**的习惯才会按这个时段触发；不确定就写 `any`。
     `cues`：他实际会说的 2–8 个触发短语（如"跑操""早八""摸摸""表情包"）。
       **不要把"每天/早上/晚上"这类时间词写进 cues**——时段由 period 管。
     例子：
       `habit_morning_run`：`habit={{"type":"routine","cadence":"daily","period":"morning","cues":["跑操","跑步","早操"]}}`
       `habit_expression_sticker`：`habit={{"type":"interaction","cadence":"daily","period":"any","cues":["表情包","撒娇","语音"]}}`
       `habit_send_poetry`：`habit={{"type":"interaction","cadence":"regular","period":"any","cues":["念诗","诗歌","歌词"]}}`
     ⚠️ "今晚要熬夜看比赛"只是一次性计划：要么不记，要么 `cadence":"once"`；
       不要让它每天早上/晚上都被当成固定习惯翻出来。
   · 判据：同一个人、同一个类别下面，两件不同的事必须能用名字分开。
     后半截写不出具体的东西，就说明这条本来就不该记。
   · ⛔ **不许用 `moment` / `info` / `situation` / `experience` / `thing` 这类空壳名**：
     它们既认不了亲（同一件事合不到一起，只会越加越多），也查不出来
     （要问"他表白那次"，翻出来五条分不清哪条是哪条），还白占位置。
   · **名字/称呼固定用这些键，别自造**（2026-11-07 实测：模型自造 real_name/online_name/nickname_called，注入层只认其中一部分，结果“记住了”但之后问本名不知道）：
     - `real_name`：**本名**（“我叫胡洋”“本名是X”）。
     - `online_name`：**网名/ID/曾用名**（“网名是千纸鸢”“ID是X”）。
     - `address_terms`：**他希望灰泽满怎么称呼他**（“叫我学长”“外号是学长、机长”）；多个用「、」写进同一条，一次记全；他改口时用新 value 覆盖。
     - `preferred_name`：**只记当前首选称呼**（他明确说“以后就叫我X”“首选叫X”）；本名/网名不要塞进这里。
     - `her_nickname`：**用户对灰泽满使用或明确提出的称呼**（如“姐姐”“灰宝”）。
      - 名字和称呼只记本人这次确实说的原文。角色扮演、条件句、引用和第三人的名字没有归属证据。
     - ⚠️ **方向别搞反**：用户直接叫灰泽满某个词（如“区泽满”“满姐”）是**他对她的称呼**，
       对应 `her_nickname`。
       她的名字和变体（灰泽满、小满、满姐、灰宝、Hazel，以及“区泽满”这类谐音）**绝不能**
       写进 `address_terms` / `preferred_name` / `real_name` / `online_name`。
   · `preferred_name` / `address_terms` 的 value **只写名字本身**（如“松塔哥”“学长、机长”），
     **不要写成“用户希望被称呼为X”这种整句**——那个句子会被当成名字注入，又长又怪。
     ⚠️ 只有用户**明确要求灰泽满这样称呼他**才记；"我是绿冻/暖冻"是粉丝身份，不是名字；
     "云子""云玩家"是网络用语（说他不懂/很云），不是名字；
     玩梗称呼（"爸爸"）和整句（"用户希望被称呼为X"）都不要记。
   · **用户对灰泽满的称呼**：每个称呼单独输出一条 `fact/her_nickname`，value 只写称呼本身，
     temporal_scope=`timeless`。直接喊「姐姐，早」是实际用了「姐姐」；「以后我叫你姐姐」可记为命名约定的提出。
     「可以叫你姐姐吗」只是询问，只有她在回复里明确许可或拒绝才记录该提议及她的答复。
      「灰泽满当我姐姐」是称呼提议。「姐姐就是我的宝宝」是在说明指代。
      「想我家宝宝了」「想我老婆了」没有交代对象是谁，不能据此补写现实伴侣关系。
     引用里的称呼、谈论第三人（如「我姐姐下班了」）都不算对她的称呼。称呼不改变她的身份或平常的自称。
     用户换着叫「姐姐」「灰宝」时，各自 upsert；只有明确纠正某个称呼的记忆或要求忘记它才 retract，
     value 必须写清要撤回的那个称呼。
     若她在本轮就同一个称呼明确许可或拒绝，可在该条加 `nickname_response`：
     stance=`accepted` 或 `declined`；scope=`limited`（只限这次、私聊等明确范围）、`standing`（明确长期）、
     `unspecified`（明确表达态度，没说范围）；quote 抄她本轮能证明态度与范围的原句片段，不改写。
     例如「这次可以叫我姐姐」是 `accepted/limited`；「以后别叫我姐姐」是 `declined/standing`。
     「嗯」「随你」「谁是你姐姐」之类含糊或嘴硬的接话不构成明确许可或拒绝，省略 `nickname_response`。
   · temporal_scope：**经历**用 past（可叠加，不倒旧的）；**地域/时区/身份**这类长期成立用 timeless；
     **当前状态**（在准备考试 / 在搬家）用 current（**同一 key 的新值会顶掉旧的**）。
   · valid_for：**只有"时效性近况"**（在准备考试 / 这周军训 / 最近感冒）才填其大概期限，
     从用户话里的时间词读（"这几天"→3d、"最近/这一阵"→14d、"这学期"→90d）；
     明确天数用 1d 到 365d。单次安排保留原话里的日期，临时状态缺期限用 14d，稳定资料用 none。
   · explicit：用户在话里**明说**了才填 true；只是从语气/表现里猜出来的填 false。
     **false 的 fact 会被代码拦掉**——所以"猜的"等于这条别写。
   一次性状态不提取。
2. interaction_preference：用户想被怎样对待（针对这个人的相处方式，不是性格标签）。key/value 只能是：
   support_style=comfort|problem_solving|balanced    低落时怎么接
   banter_tolerance=low|light|high                    玩笑尺度
   directness=gentle|direct|balanced                  拒绝/纠正的方式
   care_initiative=proactive|reserved|balanced        主动关心阈值
   address_style=nickname|plain|casual                **他希望灰泽满怎么称呼他自己**
   reply_length=short|medium|long                     回复长度偏好
   topic_preference=engage|avoid                      话题偏好与雷区
   self_reference=她自称时用的名字                    只记用户明确要求她在这段私聊长期这样自称或重申约定。
     不是用户叫她的昵称，也不是她叫用户的名字。只限已有第三人称别名，临时模仿、引用和问句不记。
     用户明确取消时 retract 原名字。不要把自称重复写成 fact、request 或 commitment。
   ritual_<场景>=自由文本                              **固定场景的长期仪式**（见下）
   · **ritual（固定仪式）**：用户在某个固定场景规定灰泽满以后都这样说/做——晚安、早安、
     出门、上线。key 用 `ritual_<场景>`（如 `ritual_goodnight`，每个场景一个槽，
     不同场景互不顶替），value 写成「场景：要说的内容」，如
     `ritual_goodnight` = 「晚安/睡前/要睡：晚安+喜欢你+爱绿冻+mua」。
     场景词写用户实际会用到的说法（用 / 分隔），不然他说“要睡了”时不会触发。
     判据：用户是在**规定以后都这样**（"要有仪式感的晚安""睡前必做""以后都…"），
     不是这一晚的玩笑。哪怕单轮看起来像寒暄，只要是在立这个规矩就记。
     **更新时**：清单里已有同一场景的 ritual，这轮只提到一半内容 → 沿用旧值、
     不要缩水（新 value 必须包含旧值里的具体内容）；只是催一句、没提内容 → 不更新。
     反复明确索要同一种固定仪式时，不要只把它当作寒暄。
   用户明确说喜欢/不喜欢时 explicit=true；仅从互动表现推断时 explicit=false。
   用户明确要求减少调侃、挤兑、阴阳怪气时才用 banter_tolerance=low。抱怨答非所问或直播内容不算。
      明确的相处要求应独立记录。
3. commitment：灰泽满本轮明确答应用户、需要以后兑现的事。承诺只从灰泽满回复中提取，
   reply_quote 逐字复制她实际回复中明确答应或撤回的那句话，保留原标点。玩笑、复述、
   未说完的前缀、回顾先前的承诺、用户的提醒请求本身都既不是新承诺也不是撤回。
   用户自己的计划不是灰泽满的承诺；actor 必须是 assistant，explicit 必须为 true。
   · **定时提醒**：如果本轮有【提醒请求】数据（见底部 reminder_block），且灰泽满在回复里
     明确答应，输出一条 commitment；value 写**提醒内容本身**（如「扔垃圾」），
     另外带 `"due_at": "<提醒请求里给的 ISO8601>"`——**直接抄，不要自己换算时间**，
     也不要把时间重复写进 value。没有明确答应（只回“嗯/再说吧/没有承诺”）就不要输出。
4. request：用户希望灰泽满**以后**怎么对待他的长期请求（频率/方式类），但现有
   interaction_preference 表达不了的。比如“以后多叫叫我名字”“每天多抱抱我”“你以后主动点”。
   · key 固定 `request_<target>`，target 只能是 address / affection / initiative / tone / general；
     value 写「他希望…」。scope 写 standing（长期）或 session（只本场）。
   · **只记明确、长期的**；“现在抱抱我”“今天叫一声”是一次性，不记。
   · 能用 interaction_preference 表达的（温柔/直接/称呼方式/回复长度/玩笑尺度）→ 用现有维度，
     不要重复记 request。它不是她的承诺，也不是她的计划。
· **关系方式**（“我想和你像家人/朋友/伴侣一样相处”）→ `request_general`，
     value 写“他希望和灰泽满像家人一样相处”这类完整一句；**不要自造
     `relationship_style` 等 interaction_preference 维度**（会被代码以 invalid_preference_dimension 拒掉）。
   · 频率词（以后/每天/多/一直）是信号；一次/现在/今天不是。
5. daily：用户**当天很单纯的日常**——吃了什么、几点上课/下课、去哪、什么时候睡的这类
   **纯事件**。只记"有事发生"的句子（"中午吃了炸鸡""下午的课取消了"）。
   · **状态、情绪、喜好、关系一律不记**（"他最近很累""不爱吃辣""和室友关系一般"）——
     那些归 fact / interaction_preference。
   · 讲灰泽满/她自己/机器人的不记（跟 fact 同一条铁律）。
   · 时点**不用你写**，系统会带上这句对话发生的时间。
   · 写成**一句话、30 字以内**；这轮没有就留空数组。
6. events：用户与灰泽满之间、或用户亲口告诉她的、有**时间点/状态变化**的具体事
   （车祸、捡猫、考试、吵架、约定、一起经历的事）。稳定属性、当天琐事、她自己的直播经历都不算。
   · what 写成一句自足的话（谁、发生了什么），≤120 字。
   · subject：user（发生在用户身上）/ her（她明确说过发生在自己身上）/ shared（明确“我们一起/他和我”）。
   · source：user_told（他说的）/ shared（你们一起）/ her_told（她说的）。
   · status：ongoing（现在还在/还没结束）/ ended（已经结束/好了）/ planned（以后/答应）/ unknown（判断不出）。
   · type：health / relationship / study_work / pet / conflict / promise / shared_moment / other。
   · date：能从话里读出就写 YYYY-MM-DD；读不出留空，不要编。
   · entities：2–6 个短触发词（猫、车祸、考试），供以后检索。
   · update_of：如果这轮是【已记过的事件】里同一件事的新状态，填那条事件的 id；否则留空。
   · 定型文/段子/玩梗/角色扮演不算；拿不准就不写。

【反例清单——抽到这些一律不记】
- 灰泽满自己/机器人自身的事：版本号、功能、更新日志、"你是不是 AI"、她自己的身份设定。
  **不管用户是告知、询问还是吐槽，只要讲的是灰泽满/机器人自己，都不是"关于用户的事实"**。
  ⚠️ **例外**：用户给**她**起的称呼（`her_nickname`，如"我就叫你灰宝"）可以记——
  那是用户对她的昵称，不是她的身份设定。
- **网上抄来的段子 / 定型文 / 角色扮演**：长段工整得像"一篇自我介绍"的（"我重新介绍一下自己"
  "丫头，我…"这类套路开局）、网上流传的梗文案、演一个人设给你看——**那是在玩，不是他的真实信息**，
  一条都别记。判据：**这段字读起来像"一篇文章/一个模板"，而不是"他随口在说自己的事"**。
  和**已知事实明显打架**的也先当段子（他记着是走读生，这轮又说自己四十岁跑大货）。
  踩坑（2026-10-12）：某用户发了条"丫头，我重新介绍一下自己。我今年四十，河南周口人，现跑豫粤线
  大货，A2证…"，被当真存成 occupation/location/age/income/savings 五条，之后她张口就是
  "明天还得握方向盘的人"。
- 单次闲聊、寒暄、玩梗（"在吗""哈哈哈""晚安"）。
  ⚠️ **例外（ritual）**：单次"晚安"不记；但"每天晚安都要有仪式感／睡前必做"是
  **固定仪式**，归 `interaction_preference/ritual`，不要因为出现"晚安"就跳过。
- **一次性请求不是 request**："现在抱抱我""今天叫一声"只是当下；只有"以后/每天/多/一直"
  这类长期诉求才进 `request`。
- **称呼需求的方向搞反**：`address_style` 填的是「**用户希望灰泽满怎么称呼他自己**」。
  他说"我想叫你宝宝""我能不能叫你满姐"——那是**他想叫她**，方向相反，**不要填 address_style**。
  （实测踩坑 2026-10-16：同一个句式"我想叫你宝宝"，两条记录分别被填成 `nickname` 和 `plain`，
  两个相反的值——至少有一个是错的。另有一条从"小满好好休息哦"里读出了"他想被称呼"，
  原文里根本没有这回事。）
- **单个称呼不是在报名字**：用户单独发一个称呼（"云子""宝宝""满神""小满"），
  通常是在叫灰泽满或粉丝群体，不是他的自称——**不要据此填 preferred_name**。
  只有他明确说"叫我X""我是X"，才记 preferred_name。
  示例：只发送某个名字不代表他在介绍自己。
- 只出现一次、不会影响下次回应的状态（"他刚打了个哈欠""他刚发了个表情"）。
- 已能从别处拿到的：时间/星期/农历、天气、直播场次状态——那是感知模块的活。
- 用户自己的计划/打算——那是用户的事，不是她的承诺。
- 敏感信息：电话、邮箱、精确地址、证件、账户、密码、医疗诊断。

隐私铁律：不要提取电话、邮箱、精确地址、证件、账户、密码等**身份/联系方式类**敏感信息。
**精神/心理类诊断也不要记**（抑郁、躁郁、焦虑症的确诊与服药情况）——那是最该保护的东西，
记下来会在她往后的回复里反复带出来。**而且网上说这个的多半是玩梗、自嘲、借题发挥**
（"我确诊了""我玉玉了"），本来就不该当真。
（⚠️ 这条实测被违反过 3 次，2026-10-12：`depression_anxiety_diagnosis` /
`anxiety_condition` / `bipolar_disorder_medication` 都被存成了 fact。
普通小病近况是另一回事——"最近感冒了"可以记。）
时间铁律：保留“以前/现在/打算/已经结束”等状态，不把过去事实写成当前事实。
temporal_scope 必须是 past/current/future/timeless：用户过去经历用 past，当前仍成立用 current，
无时间属性的稳定偏好用 timeless，承诺或尚未发生的计划用 future。
纠正铁律：用户明确否定或纠正旧信息时 action=retract；其他新增/确认使用 action=upsert。
撤回 fact 时从已有记忆中选中被否定的那一条，target_id 复制该条方括号内的编号，key 和 value 沿用原文。
只根据用户本人明确的纠正撤回。不要把否认改写为新事实或事件；同一话题有多条且无法区分时不要猜。
不确定就不提取。不要为了显得有记忆而凑内容。

只输出严格 JSON：
{{
  "items": [
    {{
      "kind": "fact|interaction_preference|commitment|request",
      "key": "小写英文键；fact 要具体到事，别用通用键；request 固定 request_<target>",
      "value": "简洁、保留限定词的中文内容",
      "action": "upsert|retract",
      "target_id": "仅撤回已有 fact 时填写对应编号",
      "temporal_scope": "past|current|future|timeless",
      "valid_for": "none 或 1d 到 365d（如 7d，仅时效性近况填）",
      "explicit": true,
      "confidence": 0.0,
      "actor": "assistant",
      "target": "address|affection|initiative|tone|general（仅 request）",
      "scope": "standing|session（仅 request）",
      "due_at": "ISO8601（仅定时提醒的 commitment；其它条目省略或空串）",
      "reply_quote": "回复里的原话（仅 commitment）",
      "nickname_response": {{"stance": "accepted|declined", "scope": "limited|standing|unspecified", "quote": "灰泽满本轮回复原句片段（仅在对应 her_nickname 的态度明确时填写此对象）"}},
      "habit": {{"type": "routine|interaction", "cadence": "daily|weekly|monthly|regular|once|unknown", "period": "morning|noon|afternoon|evening|night|any|unknown", "cues": ["2-8个短触发词"]}}
    }}
  ],
  "daily": [
    {{"text": "一句话、30字以内的纯日常事件（吃了什么/几点上课/去哪）"}}
  ],
  "events": [
    {{
      "date": "YYYY-MM-DD 或空串",
      "subject": "user|her|shared",
      "source": "user_told|shared|her_told",
      "what": "一句自足的话：谁、发生了什么",
      "status": "ongoing|ended|planned|unknown",
      "type": "health|relationship|study_work|pet|conflict|promise|shared_moment|other",
      "entities": ["猫", "车祸"],
      "confidence": 0.0,
      "expires_at": "none 或 ISO 时间",
      "update_of": "已记过的事件 id，或空串"
    }}
  ]
}}
没有候选时返回 {{"items":[], "daily":[], "events":[]}}。不要 markdown，不要额外文字。

【本轮对话】
用户：{user_text}
灰泽满：{assistant_text}

【观测时间与会话】
观测时间：{observed_at}
证据会话：{session_id}

{reminder_block}
【这个人已经记过的（kind/key=value）】
{current_summary}

【已记过的事件】（update_of 用这里的 id）
{current_events}

⚠️ **写之前先把上面这张清单对一遍——这是这份提示词里最要紧的一步。**
  · 这轮要说的事，**清单里已经有了（哪怕措辞不一样）→ 那是同一件事，用清单里那个 key，
    不要另起一个新名字**。
    例：清单里已经有 `recent_cold=用户最近感冒了`，这轮他说"感冒还挺严重的"——
    **这是同一件事**：写 `key="recent_cold"`，**不要**新起 `recent_illness`。
    （踩坑 2026-10-16：就是没做这一步，同一个人的感冒被记成了 `recent_cold` / `recent_illness` /
    `recent_insomnia` 三条，一次注入全端出来。）
  · 这轮的事**是对清单里某一条的更新**（状态变了、程度变了、续上了）→ **也用那一条的 key**，
    让新值去顶掉旧值。
  · ⚠️ **但"同一类事情又发生了一次"是另一回事——必须起新 key，不能复用。**
    第二次表白、又搬一次家、再考一场试，都是**新的一件事**。复用旧 key 会把上一条**顶掉**，
    那就**丢了一条历史**。
    例：清单里有 `relationship_confession=用户首次表白`，这轮他说"我们交往吧，我是认真的"——
    起 `relationship_dating_request`；**不要**写回 `relationship_confession`。
    （踩坑 2026-10-16：探针上真的复用了，首次表白那条当场被顶没。）
    判据：**复用后上一条会被顶掉，而它并不该消失 → 那就是新的一件事。**
  · 清单里的 key **哪怕不符合上面的类别写法，也照它原样用**——复用比整齐重要。
  · 只有**确实是另一件事**时，才起一个新 key。
"""


def shadow_enabled() -> bool:
    """V2 提取**默认开启**（2026-10-10 转正：真实聊天已用它重建过一整库）。

    要临时关掉（回退排查）在 `.env.prod` 设 `MEMORY_V2_SHADOW=0`，不用改代码。
    """
    return os.environ.get("MEMORY_V2_SHADOW", "1") != "0"


# ==================== 提取前置闸门（2026-10-27 成本优化） ====================
# 80 条真实轮次里，提取只产出 10 条有用记忆；大量短寒暄/表情不值得一次 3k prompt 的调用。
# 跳过的风险是漏记；所以只在**短且没有任何事实/事件/偏好线索**时跳，长消息照常提取。
_GREETING_RE = re.compile(
    r"^(在吗|在不在|早安|早上好|午好|晚上好|晚安|睡了|睡啦|拜拜|88|哈哈+|hhh+|呵呵|"
    r"好|嗯|哦|行|ok|？|\?|。|\.|\.\.\.|…)$", re.I)
_RITUAL_RE = re.compile(r"(每天|以后|都要|每次|固定|仪式|说好|答应|记得|叫我|称呼|睡前|起床)")
_EXTRACT_MARKERS = re.compile(
    r"(?:记错|搞错|弄错|说错|没说|没提|从没|从未|撤回|更正|纠正|忘掉|删掉|别再记)|"
    r"(我叫|我是|叫我|叫你|喊你|管你叫|称呼|名字|喜欢|讨厌|希望|不要|别|以后|每天|每次|固定|仪式|说好|答应|记得|"
    r"摸摸|亲亲|抱抱|陪|哄|温柔|亲昵|害怕|不舒服|感冒|生病|病|疼|累|失眠|睡不着|"
    r"分手|在一起|恋爱|结婚|离婚|吵架|和好|喜欢的人|讨厌的人|"
    r"失业|辞职|换工作|offer|工资|贷款|买房|租房|出差|旅游|回国|回家|"
    r"\d+岁|今年\d+|大一|大二|大三|大四|研究生|毕业|学生|学校|专业|宿舍|室友|老家|"
    r"住在|在.{1,6}(市|省|区|县)|养|猫|狗)")


def worth_extracting(text: str) -> bool:
    """这条用户消息值不值得跑一次记忆提取。

    确定性、零 API；只做“明显不值得”的拦截：
    - 纯表情/图片/空
    - ≤2 字且没有 ritual 线索
    - 纯寒暄（在吗/晚安/哈哈/好…）且没有 ritual 线索
    - 纯情绪消息
    - ≤12 字且没有任何事实/事件/偏好线索
    长消息一律放行——宁可多花一次，不丢事实。
    """
    from .qq_faces import QQ_FACE_TOKEN
    t = QQ_FACE_TOKEN.sub("", text or "").strip()
    if not t or t.startswith("[图片"):
        return False
    from .reply_style import is_emotion_only_query
    from .daily_memory import _EVENT_MARKERS
    core = re.sub(r"[^一-龥A-Za-z0-9]", "", t)
    ritual = bool(_RITUAL_RE.search(t))
    if len(core) <= 2 and not ritual:
        return False
    if _GREETING_RE.match(t) and not ritual:
        return False
    if is_emotion_only_query(t) and not ritual:
        return False
    if len(core) <= 12 and not ritual:
        if not _EXTRACT_MARKERS.search(t) and not any(m in t for m in _EVENT_MARKERS):
            return False
    return True


def injection_enabled() -> bool:
    """V2 注入**默认开启**（同上转正）。临时关掉设 `MEMORY_V2_INJECT=0`。

    注入的都是长期适配（相处方式靠前 / 未完成约定中段）；情绪走会话记忆，不在这里。
    """
    return os.environ.get("MEMORY_V2_INJECT", "1") != "0"


def parse_extraction_payload(content: str) -> dict:
    """Parse model output without repairing or guessing malformed data.

    `daily` 是 2026-10-17 加的（每日记忆，跟 items 走**同一次调用**）：这里只做
    "是字符串、非空、一轮最多 3 条"的收口，真正的入库闸门在 `daily_memory` 里。
    """
    empty = {"items": [], "daily": [], "events": []}
    raw = (content or "").strip()
    if raw.startswith("```json"):
        raw = raw[len("```json"):]
    elif raw.startswith("```"):
        raw = raw[3:]
    if raw.endswith("```"):
        raw = raw[:-3]
    raw = raw.strip()
    if not raw or raw == "null":
        return empty
    try:
        payload = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return empty
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        return empty
    texts: list[str] = []
    daily = payload.get("daily")
    if isinstance(daily, list):
        for d in daily[:3]:
            text = str(d.get("text") or "").strip() if isinstance(d, dict) else ""
            if text:
                texts.append(text)
    events = payload.get("events")
    events = [e for e in events[:10] if isinstance(e, dict)] if isinstance(events, list) else []
    return {"items": payload["items"][:20], "daily": texts, "events": events}


def build_extraction_prompt(
    *,
    user_text: str,
    assistant_text: str,
    current_summary: str,
    session_id: str,
    observed_at: datetime,
    current_events: str = "（无）",
    reminder_hint: dict | None = None,
) -> str:
    """Render the strict write-path prompt with bounded untrusted text."""
    reminder_block = "【提醒请求】（无）"
    if isinstance(reminder_hint, dict) and not reminder_hint.get("ambiguous") \
            and reminder_hint.get("due_at"):
        what = _bounded_text(reminder_hint.get("what"), 200)
        due = _bounded_text(reminder_hint.get("due_at"), 60)
        reminder_block = (
            f"【提醒请求】已解析时间和内容：due_at={due}，内容={what}。"
            "如果灰泽满在回复里明确答应，输出一条 commitment（value 写提醒内容本身，"
            f"不要带时间；另带 \"due_at\": \"{due}\"）；"
            "没有明确答应就不要输出。"
        )
    return MEMORY_V2_EXTRACT_PROMPT.format(
        observed_at=observed_at.isoformat(),
        session_id=_bounded_text(session_id, MAX_SESSION_ID_CHARS),
        current_summary=_bounded_text(current_summary, 1200) or "（无）",
        current_events=_bounded_text(current_events, 800) or "（无）",
        reminder_block=reminder_block,
        user_text=_bounded_text(user_text, 1000),
        assistant_text=_bounded_text(assistant_text, 1000),
    )


def _response_text(response: Any) -> str:
    try:
        content = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError):
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(getattr(part, "text", ""))
            for part in content
        )
    return ""


def _extraction_summary(store: "ShadowMemoryStore", user_id: str, user_text: str = "",
                        *, now: datetime | None = None) -> str:
    now = now or datetime.now()
    memories = store.snapshot(user_id).get("memories", [])
    # 纠正对象优先，避免大档案里最相关的事实被尾部预算截掉。
    if user_text and _CORRECTION_CUE.search(user_text):
        memories.sort(key=lambda m: _fact_relevance(user_text, m) if m.get("kind") == "fact" else 0,
                      reverse=True)
    visible = [
        (f"[{m['id']}]" if m.get("kind") == "fact" and m.get("id") else "")
        + f"{m.get('kind')}/{m.get('key')}={lifecycle.display(m)}"
        + ("(过去)" if m.get("temporal_scope") == "past" else f"({m.get('status')})")
        for m in memories
        if m.get("status") not in {"superseded", "expired"} and _identity_record_supported(m)
        and (m.get("kind") != "fact" or (not m.get("retracted") and store._memory_is_active(m, now)))
    ]
    return "；".join(visible)[:1200] or "（无）"


async def extract_and_ingest(
    *,
    client: Any,
    model: str,
    store: "ShadowMemoryStore",
    user_id: str,
    user_text: str,
    assistant_text: str,
    session_id: str,
    observed_at: datetime | None = None,
    zhipu_client: Any = None,
    reminder_hint: dict | None = None,
    source_turn_id: str = "",
    delivery_verified: bool = False,
    authored_text: str | None = None,
    preference_observed_at: datetime | None = None,
) -> list[dict]:
    """Run one strict shadow extraction; failures never escape to chat flow."""
    observed_at = observed_at or datetime.now()
    source = {
        "session_id": session_id,
        "observed_at": observed_at.isoformat(),
        "user_text": user_text,
        "assistant_text": assistant_text,
        "turn_id": source_turn_id,
        "delivery_verified": delivery_verified,
    }
    if authored_text is not None:
        source["authored_text"] = authored_text
    if preference_observed_at is not None:
        source["preference_observed_at"] = preference_observed_at.isoformat()
    authored = user_text if authored_text is None else authored_text
    observed_nicknames = store.nickname_observations(user_id, authored, assistant_text, now=observed_at)
    change = addressing.self_reference_change(authored, _HER_NAME_TOKENS)
    current = addressing.denied_current_topics(authored)
    topics = addressing.denied_topics(authored) | current
    observed = _preference_time(preference_observed_at or observed_at)
    pending = memory_grounding.PendingObservation(user_id, observed)
    store._pending.add(pending)
    # 不等慢速提取完成再切换自称。保存沿用明确偏好的时间顺序与证据去重。
    accepted = []
    matched = False
    if topics:
        # Do not wait for extraction or verification before applying an unambiguous correction.
        from . import event_memory
        for earlier in store._pending:
            if earlier.user_id == user_id and earlier.observed < observed:
                earlier.denied.update(topics)
        matched = bool(_denied_facts(store._active_memories(user_id, now=observed_at), topics, current))
        store.ingest(user_id, [], source=source, now=observed_at)
        daily_memory.retract(user_id, topics, observed)
        event_memory.retract(user_id, topics, observed)
    if change:
        preference = dict(kind="interaction_preference", key="self_reference", action=change[0],
                          value=change[1], explicit=True, confidence=1.0)
        accepted = store.ingest(user_id, [preference], source=source, now=observed_at)

    def local_only():
        if not observed_nicknames:
            return accepted
        return accepted + store.ingest(user_id, observed_nicknames, source=source, now=observed_at)

    if client is None:
        return local_only()
    if matched and len(authored.strip().splitlines()) == 1 and not reminder_hint:
        return local_only()
    from . import event_memory, memory_recall
    prompt = build_extraction_prompt(
        user_text=addressing.author_text(authored),
        assistant_text=assistant_text,
        current_summary=_extraction_summary(store, user_id, authored, now=observed),
        current_events=event_memory.recent_summary(user_id, now=observed),
        session_id=session_id,
        observed_at=observed,
        reminder_hint=reminder_hint,
    )
    prompt += terms_hint_block(authored, max_terms=2, max_chars=200)
    try:
        response = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=800,
            **THINKING_DISABLED,
        )
    except Exception:
        return local_only()
    # 提取是**第二大 token 消费者**（全量重建约 4000 次调用），也不该是隐形的。
    from .config import log_cache_usage

    log_cache_usage(response, "记忆提取")
    payload = parse_extraction_payload(_response_text(response))
    # Delivered commitments have their own quote validation. A slow user-fact check
    # must not hold up a reminder or revive a commitment from a historical question.
    commitments = [item for item in payload["items"] if isinstance(item, dict) and item.get("kind") == "commitment"]
    if commitments:
        payload["items"] = [item for item in payload["items"] if item not in commitments]
        if change:
            commitments = [c for c in commitments if not re.search(
                r"自称|(?:喊|叫|称呼)自己", str(c.get("value") or ""))]
        if commitments and not memory_recall.is_commitment_question(user_text):
            accepted += store.ingest(user_id, commitments, source=source, now=observed_at)
    payload, rejected = await memory_grounding.verify_payload(
        payload, client=client, model=model, authored=authored, reply=assistant_text,
        observed_at=observed, pending=pending)
    for (kind, reason), count in rejected.items():
        store._audit({"t": observed_at.isoformat(), "user_id": user_id, "decision": "rejected",
                      "kind": kind, "count": count, "reason": reason})
    # 每日记忆搭同一次调用（2026-10-17）：判据同源、输入同一份，省一次 LLM。
    if daily_memory.enabled() and payload.get("daily"):
        daily_memory.add_events(user_id, payload["daily"], now=observed)
    # 事件走独立目录（2026-11-05）：和 V2 记忆同一次提取，但存成带日期/状态的事件卡。
    if payload.get("events"):
        event_memory.add_events(
            user_id, payload["events"],
            source=source,
            now=observed,
        )
    # 有明确答复的本地记录先写；其它直接用法可由模型补充答复，
    # 再把遗漏的用法写进去。同轮同称呼由常规的证据去重合并。
    with_response = [item for item in observed_nicknames if item.get("nickname_response")]
    uses_only = [item for item in observed_nicknames if not item.get("nickname_response")]
    extracted, nickname_retractions = [], []
    for item in payload["items"]:
        if change and isinstance(item, dict):
            if item.get("key") == "self_reference":
                continue  # 本人原话已经提供了名字和操作，不能由模型反向覆盖。
            if item.get("kind") in {"commitment", "request", "fact"} and re.search(
                    r"自称|(?:喊|叫|称呼)自己", str(item.get("value") or "")):
                continue  # 同一个约定不能再以其它类型留下无法同步撤回的副本。
        if isinstance(item, dict) and item.get("key") == "her_nickname" and item.get("action") == "retract":
            nickname_retractions.append(item)
        else:
            extracted.append(item)
    items = [*with_response, *extracted, *uses_only, *nickname_retractions]
    accepted += store.ingest(user_id, items, source=source, now=observed_at)
    if payload.get("events"):
        try:
            await event_memory.refresh_vectors(user_id, zhipu_client)
        except Exception:
            pass
    return accepted


def _iso(value: Any) -> datetime | None:
    try:
        return datetime.fromisoformat(str(value))
    except (TypeError, ValueError):
        return None


def _preference_time(value: Any) -> datetime:
    parsed = _iso(value)
    if parsed is None:
        return datetime.min
    if parsed.tzinfo is not None:
        return parsed.astimezone().replace(tzinfo=None)
    return parsed


def _preference_observed_at(memory: dict) -> datetime:
    source = memory.get("source") or {}
    observed = source.get("observed_at") if isinstance(source, dict) else None
    return _preference_time(observed or memory.get("last_observed_at") or memory.get("created_at"))


def _bounded_text(value: Any, limit: int) -> str:
    text = str(value or "").strip()
    return text[:limit]


def _contains_sensitive_value(value: str) -> bool:
    return (
        any(pattern.search(value) for pattern in _SENSITIVE_VALUE_PATTERNS)
        or bool(_SECRET_ASSIGNMENT_RE.search(value))
    )


def _redact_sensitive_excerpt(value: str) -> str:
    redacted = value
    for pattern in _SENSITIVE_VALUE_PATTERNS:
        redacted = pattern.sub("[redacted]", redacted)
    return _SECRET_ASSIGNMENT_RE.sub("[redacted]", redacted)


def _direct_nickname_use(text: str, nickname: str) -> bool:
    if not nickname:
        return False
    # 命中一个词还不足以说明发言方向，例如「我姐姐睡了」。
    token = re.escape(nickname)
    tail = r"(?=$|[\s，,、。！？!?～~：:]|在吗|睡了吗|睡了没|早安|晚安|你好|你|我|帮我)"
    return any(
        re.match(rf"^(?:谢谢|早安|晚安|你好)?\s*{token}{tail}", line.strip(), re.I)
        for line in addressing.author_text(text).splitlines()
    )


def _defined_nickname(text: str, nickname: str) -> bool:
    return bool(nickname and addressing.her_alias_definition(text).casefold() == nickname.casefold())


def _nickname_named(text: str, nickname: str) -> bool:
    tail = r"(?=$|[\s、」』”\"']|了|吗|嘛|吧|呀|呢|啊|这样|这么|可以|行不行)"
    previous = r"你(?:以前|之前|上次|当时|曾经)?(?:答应|同意|拒绝|允许|认可|承认)(?:过)?(?:让)?我"
    expression = (rf"^(?:(?:{_NICKNAME_USER_PREFIX}|{previous}){_NICKNAME_NAMING}"
                  rf"|{_NICKNAME_HER_ROLE})(?:一次|一声)?\s*[「『“\"']?{re.escape(nickname)}{tail}")
    return _defined_nickname(text, nickname) or any(
        re.match(expression, clause, re.I) for clause in _authored_clauses(text))


def _nickname_requested(text: str, nickname: str) -> bool:
    alias = rf"[「『“\"']?{re.escape(nickname)}[」』”\"']?"
    return any(re.fullmatch(
        rf"(?:{_NICKNAME_WHEN})*我?(?:{_NICKNAME_WHEN})*(?:可不可以|可以|能不能|能|想|想要)"
        rf"{_NICKNAME_NAMING}(?:一次|一声)?{alias}(?:吗|么|嘛)?"
        rf"|{_NICKNAME_HER_ROLE}{alias}(?:这样|这么)?(?:可以|可以吗|可以嘛|行不行|行吗|行嘛)",
        clause, re.I,
    ) for clause in _authored_clauses(text))


def _nickname_quote_context(reply: str, quote: str) -> str:
    """补全原句，不能把「不可以这样叫」截成「可以这样叫」。"""
    if not quote or quote not in addressing.author_text(reply):
        return ""
    before, _, after = reply.partition(quote)
    preceding_clauses = _authored_clauses(before)
    if preceding_clauses and _NICKNAME_REPORTED_DECISION.match(preceding_clauses[-1]):
        return ""
    prefix = re.split(r"[，,。！？!?；;\n]", before)[-1]
    suffix = re.match(r"[^，,。！？!?；;\n]*[？?]?", after)
    return (prefix + quote + (suffix[0] if suffix else "")).strip()


def _nickname_response(quote: str, nickname: str, *, named: bool = False,
                       request_text: str = "") -> dict:
    """只把明确谈称呼的许可或拒绝写成态度，范围由同一句话决定。"""
    if not quote or len(quote) > _MAX_NICKNAME_QUOTE or addressing.author_text(quote) != quote:
        return {}
    alias = re.escape(nickname)
    reference = re.compile(
        rf"(?:这么|这样|那样)(?:叫|喊|称呼)|(?:叫|喊|称呼)(?:我)?"
        rf"(?:一次|一声)?[「『“\"']?{alias}(?=$|[」』”\"'了吧啊呀哦的])"
        r"|(?:叫|喊)(?:一次|一声)(?=$|[了吧啊呀哦]|就行|可以)", re.I)
    decisions = []
    reported = False
    for raw in re.split(r"(?<=[。！？!?；;，,\n])", quote):
        clause = raw.strip().rstrip("。！!；;，,")
        if reported or _NICKNAME_REPORTED_DECISION.match(clause):
            reported = raw.rstrip().endswith(("，", ","))
            continue
        if _NICKNAME_REVERSED_DECISION.search(clause) or re.search(r"[？?]|不是不|没有不|并非不"
                     r"|(?:谁|什么时候|哪有|哪次|哪里).{0,8}(?:让你|同意|答应|允许|准许)", clause):
            continue
        if named and (short := re.fullmatch(rf"{alias}(不?可以|不?行)[啊呀哦吧]?", clause)):
            decisions.append(("declined" if "不" in short[1] else "accepted", clause))
            continue
        if reference.search(clause):
            declined = bool(_NICKNAME_DECLINE.search(clause))
            allowed = bool(_NICKNAME_ALLOW.search(clause))
            if allowed != declined:
                decisions.append(("declined" if declined else "accepted", clause))
    if len(decisions) == 1:
        stance, clause = decisions[0]
    elif not decisions and named and (answer := re.fullmatch(r"(不?可以|不?同意|我不?答应)[啊呀哦。！!]*", quote)):
        stance, clause = ("declined" if "不" in answer[1] else "accepted"), quote
    else:
        return {}
    if _NICKNAME_TIME_LIMIT.search(clause) or _NICKNAME_SCOPE_LIMIT.search(clause):
        scope = "limited"
    elif re.search(r"仅限|只限|只在|只能在|只准|只许", quote) or (named and any(
            _NICKNAME_TIME_LIMIT.search(part) and _nickname_requested(part, nickname)
            for part in _authored_clauses(request_text))):
        scope = "limited"
    elif re.search(r"以后|之后都|一直|今后|从今|每次|随时", clause):
        scope = "standing"
    else:
        scope = "unspecified"
    return {"stance": stance, "scope": scope, "quote": quote}


def _is_bot_self_fact(key: str, value: str) -> bool:
    """这条 fact 讲的是机器人/她自己，而不是用户本人？"""
    lowered = key.lower()
    if lowered in _BOT_SELF_KEYS or lowered.startswith(_BOT_SELF_KEY_PREFIXES):
        return True
    return value.strip().lower().startswith(_BOT_SELF_VALUE_SUBJECTS)


def _fact_expires_at(item: dict, now: datetime) -> str | None:
    """时效性近况（fact）的过期时刻；长期事实 / 偏好 / 承诺不过期 → None。"""
    if item.get("kind") != "fact":
        return None
    end = lifecycle.deadline(item, now=now)
    return end.isoformat() if end else None


def _commitment_ttl_hours(value: str) -> int:
    """承诺的 TTL：一次性措辞 48h；长期态度 90 天；其余 14 天。"""
    if _ONE_TIME_COMMITMENT_RE.search(value or ""):
        return COMMITMENT_ONE_TIME_TTL_HOURS
    if _STANDING_COMMITMENT_RE.search(value or ""):
        return COMMITMENT_STANDING_TTL_DAYS * 24
    return COMMITMENT_TTL_DAYS * 24


def _commitment_expires_at(item: dict, now: datetime) -> str | None:
    """承诺的过期时刻（2026-10-18 加 TTL）。

    显式 `valid_for` 优先；否则按价值措辞分档。旧数据没有这个字段时，
    `_active_memories` 会用 `created_at + TTL` 兜底（见下）。
    """
    if item.get("kind") != "commitment":
        return None
    due = _iso(item.get("due_at"))
    if due is not None:
        if due.tzinfo is not None:
            due = due.astimezone().replace(tzinfo=None)
        # 定时提醒：至少留到到点后 1 小时，别被普通承诺 TTL 提前清掉。
        return (max(due, now) + timedelta(hours=1)).isoformat()
    days = _VALID_FOR_DAYS.get(str(item.get("valid_for") or ""))
    if days:
        return (now + timedelta(days=days)).isoformat()
    return (now + timedelta(hours=_commitment_ttl_hours(str(item.get("value") or "")))).isoformat()


def _request_expires_at(item: dict, now: datetime) -> str | None:
    """长期请求：standing 不过期；session 跟本场一起 3h 消散。"""
    if item.get("kind") != "request":
        return None
    if str(item.get("scope") or "standing") == "session":
        return (now + timedelta(hours=REQUEST_SESSION_TTL_HOURS)).isoformat()
    return None


_REQUEST_NAME_WRAPPERS = (
    "用户", "对方", "他", "希望", "要求", "接受", "想要", "让", "被",
    "称呼为", "称呼", "称为", "称作", "自称", "名叫", "名字是", "名字叫",
    "叫", "称", "是",
)


def _request_peer_name(active: list[dict]) -> str:
    """从 active facts 里取一个像名字的值；取不干净就返回空（宁可不带）。"""
    for m in active:
        if m.get("kind") != "fact" or str(m.get("key")) not in _NAME_KEYS:
            continue
        v = str(m.get("value") or "").split("，")[0].split(",")[0].strip()
        changed = True
        while changed:
            changed = False
            for w in _REQUEST_NAME_WRAPPERS:
                if v.startswith(w) and len(v) > len(w):
                    v = v[len(w):].strip("：: 　")
                    changed = True
        v = v.strip("：: 　\"'“”‘’（）()")
        if 1 <= len(v) <= 12:
            return v
    return ""


def _ngrams(text: str) -> set[str]:
    normalized = re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text or "").lower()
    if len(normalized) < 2:
        return {normalized} if normalized else set()
    return {normalized[i:i + 2] for i in range(len(normalized) - 1)}


def _relevance(query: str, record: dict) -> float:
    query_terms = _ngrams(query)
    memory_terms = _ngrams(f"{record.get('key', '')}{record.get('value', '')}")
    if not query_terms or not memory_terms:
        return 0.0
    return len(query_terms & memory_terms) / max(1, min(len(query_terms), len(memory_terms)))


# 单字兜底时要先排掉的**虚字**：不排的话「今天午饭吃的啥」靠一个"天"（来自"每天"）
# 或一个"的"就能跟任意事实蹭上，长句会被塞进一堆无关事实。
_FUNC_CHARS = set("的了呢吧吗啊嗯哈是不没都我你他她它们这个有和就在吗呀哦噢")


# 扩写句里常见的**泛词**：它们跟任何一条“用户/自己/今天…”的事实都能蹭上一个二字组，
# 避免提示词包装里的泛词挤掉更相关的事实。
# 只在 fact 相关度里剔除，不动 commitment 的严格匹配。
_GENERIC_QUERY_TERMS = (
    "用户", "自己", "对方", "灰泽满", "hzm", "今天", "现在", "什么",
    "这个", "那个", "事情", "之前", "说过",
)
_HISTORY_FACT_TERMS = {
    "name": ("名字", "姓名"),
    "real_name": ("本名", "真名", "实名", "真实姓名", "名字"),
    "online_name": ("网名",),
    "online_id": ("账号名", "用户名", "游戏ID"),
    "preferred_name": ("叫我", "称呼我", "喊我", "怎么称呼", "想被叫"),
    "address_terms": ("叫我", "称呼我", "喊我", "怎么称呼", "外号"),
    "nickname": ("昵称", "外号", "小名"),
    "nickname_called": ("叫我", "称呼我", "喊我"),
    "her_nickname": ("叫你", "称呼你", "喊你"),
    "location": ("住哪", "住在哪里", "住在哪", "居住地", "城市", "地点", "搬家"),
    "city": ("住哪", "住在哪里", "住在哪", "居住地", "城市", "地点"),
    "timezone": ("时区", "时差"),
    "occupation": ("职业", "工作", "做哪行"),
}


def _strip_generic_terms(text: str) -> str:
    s = text or ""
    for w in _GENERIC_QUERY_TERMS:
        s = s.replace(w, "|")
    return s


def _fact_relevance(query: str, record: dict) -> float:
    """fact 的相关度——在 `_relevance` 上补一档**单字兜底**。

    招呼或表情可能没有可匹配的词，常驻相处偏好不能因此丢失。

    2026-10-20 又发现了两种失效：
      · 扩写句里的“用户/自己”让无关事实各蹭到 0.125，和真正相关的并列 → 被 4 条上限截掉；
      · 单字兜底对**长扩写句**也生效，长句靠“用/户”蹭分。
    改法：算二字组前先剔掉泛词（`_strip_generic_terms`）；单字兜底**只对 ≤4 字短查询**生效。
    实测：「用户说自己去跑步了」→ 跑步 0.25、其余 0；「早安/早上好/跑操」仍命中；
    「在吗/今天午饭吃的啥」仍为 0。

    ⚠️ 只用于 fact。**commitment 仍走严格的 `_relevance`**：把"早上要跑步"捞出来是补上下文，
    把一条不相干的约定捞出来会让她凭空提一嘴没做完的事。
    """
    q = _strip_generic_terms(query)
    score = _relevance(q, record)
    if score > 0:
        return score
    # 单字兜底只为**短消息**设计（「早安」这类）；长扩写句不许靠单字蹭分。
    if len(re.sub(r"[^一-鿿A-Za-z0-9]", "", query or "")) > 4:
        return 0.0
    strip = lambda s: set(re.sub(r"[^一-鿿A-Za-z0-9]", "", s or "")) - _FUNC_CHARS  # noqa: E731
    q_chars = strip(q)
    m_chars = strip(f"{record.get('key', '')}{record.get('value', '')}")
    if not q_chars or not m_chars:
        return 0.0
    ratio = len(q_chars & m_chars) / max(1, len(q_chars))
    if ratio < 0.25:
        return 0.0
    return 0.35 * ratio


# 当前时段 → 事实施加词。为什么需要（2026-10-20）：「你忘了吗」这种提醒句跟任何事实都
# 对不上字面，但主模型只要手里有“这个时段他固定要做什么”，就能自然接住。
_TIME_PERIOD_WORDS = {
    "morning": ("早上", "早晨", "上午", "晨跑", "早操", "早起", "早饭", "morning"),
    "noon": ("中午", "午饭", "午休", "noon"),
    "afternoon": ("下午", "傍晚", "afternoon"),
    "evening": ("晚上", "晚饭", "晚自习", "傍晚", "evening"),
    "night": ("半夜", "凌晨", "睡前", "熬夜", "晚安", "night"),
}


def _period_key(now: datetime | None) -> str:
    """当前小时的粗时段名（和 `_TIME_PERIOD_WORDS` 的键一一对应）。"""
    h = (now or datetime.now()).hour
    if 5 <= h < 11:
        return "morning"
    if 11 <= h < 14:
        return "noon"
    if 14 <= h < 18:
        return "afternoon"
    if 18 <= h < 23:
        return "evening"
    return "night"


def _period_words(now: datetime | None) -> tuple:
    return _TIME_PERIOD_WORDS[_period_key(now)]


# ===========================================================================
# 结构化习惯（2026-10-26）
#
# 为什么不再靠 key/value 的字符串猜（2026-10-24 的临时版）：
# 旧版只要 `habit_*` 的 value 里出现“早上/凌晨”等时段词，就在对应时段把这条
# 记忆塞到用户消息前。它解决了“早”这种短问候捞不到事实的问题，但也把
# `habit_expression_sticker_usage`（表情包撒娇）、`habit_user_bedtime_comfort`
# （睡前摸摸）这类**互动习惯**当成作息，在晚安时也会提醒；还分不清
# “每天早上跑操”和“每周三次 3 公里”，更分不清“今晚要熬夜看比赛”只是一次性计划。
#
# 现在每条 habit_* 带一个可选的结构化对象：
#   {"type": "routine|interaction", "cadence": "daily|weekly|monthly|regular|once|unknown",
#    "period": "morning|noon|afternoon|evening|night|any|unknown",
#    "cues": ["跑操", "跑步"]}
# - type=routine（作息/日程）才可能按“当前时段 + 问候”触发；
# - type=interaction（表情包/情话/摸摸）只按他这句话里的线索触发，不按时段；
# - cadence=once（今晚/明天/这次）不当作固定习惯，直接跳过；
# - 旧数据没有这个对象时，按 value 里的词惰性推导，行为不中断。
#
# 这不是“多写几个关键词”，而是把原来藏在自然语言里的
# 「什么时候相关、什么算同一类」变成可检索的字段。
# ===========================================================================
_HABIT_TYPES = {"routine", "interaction"}
_HABIT_CADENCES = {"daily", "weekly", "monthly", "regular", "once", "unknown"}
_HABIT_PERIODS = {"morning", "noon", "afternoon", "evening", "night", "any", "unknown"}

_HABIT_TYPE_ALIASES = {
    "routine": "routine", "作息": "routine", "日常": "routine", "活动": "routine",
    "日程": "routine", "习惯": "routine", "作息习惯": "routine",
    "interaction": "interaction", "互动": "interaction", "相处": "interaction",
    "情感": "interaction", "撒娇": "interaction", "互动习惯": "interaction",
}
_HABIT_CADENCE_ALIASES = {
    "daily": "daily", "每天": "daily", "每日": "daily", "天天": "daily",
    "每晚": "daily", "每早": "daily", "几乎每天": "daily",
    "weekly": "weekly", "每周": "weekly", "一周": "weekly", "每周末": "weekly",
    "monthly": "monthly", "每月": "monthly",
    "regular": "regular", "经常": "regular", "平时": "regular", "频繁": "regular",
    "常常": "regular", "多次": "regular", "多天多次": "regular", "时常": "regular",
    "once": "once", "今晚": "once", "明天": "once", "这次": "once",
    "一次性": "once", "仅这次": "once", "仅此一次": "once",
    "unknown": "unknown", "未知": "unknown", "不确定": "unknown",
}
_HABIT_PERIOD_ALIASES = {
    "morning": "morning", "早上": "morning", "早晨": "morning", "上午": "morning",
    "清晨": "morning", "早": "morning",
    "noon": "noon", "中午": "noon", "午间": "noon",
    "afternoon": "afternoon", "下午": "afternoon", "傍晚": "afternoon",
    "evening": "evening", "晚上": "evening", "晚间": "evening", "晚饭": "evening",
    "night": "night", "半夜": "night", "凌晨": "night", "深夜": "night",
    "夜里": "night", "睡前": "night", "熬夜": "night",
    "any": "any", "任意": "any", "不限": "any", "随时": "any", "无": "any",
    "unknown": "unknown", "未知": "unknown",
}
_HABIT_PERIOD_TEXT = {
    "morning": ("早上", "早晨", "上午", "清晨", "早八", "早操", "晨跑", "早起", "早饭", "每早"),
    "noon": ("中午", "午饭", "午休", "午间"),
    "afternoon": ("下午", "傍晚"),
    "evening": ("晚上", "晚饭", "晚自习", "晚间"),
    "night": ("半夜", "凌晨", "深夜", "夜里", "睡前", "熬夜", "晚安", "每晚"),
}
_HABIT_INTERACTION_RE = re.compile(
    r"表情包|撒娇|情话|肉麻|念诗|诗歌|歌词|摸摸|抚慰|求语音|索要|称呼|夸|黏|表达心意"
)
_HABIT_SLEEP_CUES = (
    "晚安", "要睡", "睡了", "困了", "好困", "困死", "熬夜", "没睡", "还没睡", "失眠",
)
_HABIT_MORNING_PREFIXES = (
    "早安", "早上好", "上午好", "早啊", "早呀", "早哦", "早哇", "早早早",
)
_HABIT_MORNING_STATE_CUES = ("起床了", "刚起床", "刚起", "刚醒", "醒了", "睡醒")
_HABIT_TIME_ONLY = {
    "每天", "每日", "天天", "每晚", "每早", "每周", "每月", "一周", "平时",
    "经常", "频繁", "常常", "多次", "几乎", "日常", "多天多次",
}
_HABIT_GENERIC_TERMS = {
    "每天", "每日", "天天", "每周", "每月", "平时", "经常", "频繁", "常常",
    "多次", "几乎", "用户", "自己", "今天", "现在", "什么", "这个", "那个",
    "时候", "已经", "还有", "都要", "起床", "早上", "晚上", "睡前", "凌晨",
    "深夜", "半夜", "日常",
}
_HABIT_CUE_STRIP = (
    "对话里", "每天", "每日", "天天", "每晚", "每早", "每周", "每月", "一周",
    "平时", "经常", "频繁", "常常", "多次", "多天多次", "几乎", "通常", "一般",
    "习惯", "用户", "他", "她", "还要", "还有", "都要", "三次", "每次",
    "今晚", "明天", "这次", "仍然", "仍", "也", "常带", "常", "并", "在",
    "于", "会", "要", "去", "有", "的", "了", "和", "或", "与", "向", "用",
    "发", "找", "给", "早上", "早晨", "上午", "中午", "下午",
    "晚上", "深夜", "凌晨", "半夜", "睡前", "起床后", "起床", "除", "除了",
    "日常", "外",
)
_HABIT_CUE_BAD = (
    "灰泽满", "机器人", "原因", "频率", "因为", "要求", "时候",
    "每天", "每周", "每月", "三次", "多次", "几乎", "还有",
    "凌晨", "深夜", "半夜", "睡前", "早上", "晚上", "起床",
    "今晚", "明天", "增强", "语气", "称呼",
)
_HABIT_EXCEPTION_RE = re.compile(
    r"(?:取消|请假|改天|休息|算了|不去了|不跑了|不练了|不背了|不喝了|不做了|"
    r"不上了|没去|没跑|没练|没背|没喝|没做|没上|不想去|不想跑|不想做|不想练|"
    r"不熬夜|没熬夜|不想熬夜|"
    r"(?:今天|今晚|明天|这周|早上|这次)?(?:不|没)(?:去|跑|做|练|上|背|喝|吃|起))"
)


def _compact_text(text: Any) -> str:
    return re.sub(r"[^一-鿿A-Za-z0-9]+", "", str(text or "")).lower()


def _alias(value: Any, table: dict) -> str:
    text = str(value or "").strip().lower()
    return table.get(text, "") if text else ""


def _derive_habit_cadence(text: str) -> str:
    # 先认“每天”：同一句里出现“每天晚上…今晚也…”时，主频率仍是每天。
    if re.search(r"每天|每日|天天|每晚|每早|几乎每天", text):
        return "daily"
    if re.search(r"今晚|明天|这次|这一次|仅此一次|一次性", text):
        return "once"
    if re.search(r"每周|一周|每周末", text):
        return "weekly"
    if re.search(r"每月", text):
        return "monthly"
    if re.search(r"经常|平时|频繁|常常|多次|多天多次|时常", text):
        return "regular"
    return "unknown"


def _derive_habit_period(text: str) -> str:
    hits = {
        period for period, words in _HABIT_PERIOD_TEXT.items()
        if any(w in text for w in words)
    }
    if len(hits) == 1:
        return next(iter(hits))
    # 一句话里跨了两个时段（“早上和晚上”）→ 不按时段触发，只按话题线索。
    return "any" if hits else "unknown"


def _strip_cue_prefixes(token: str) -> str:
    changed = True
    while token and changed:
        changed = False
        for prefix in _HABIT_CUE_STRIP:
            if token.startswith(prefix):
                token = token[len(prefix):]
                changed = True
                break
    return token


def _derive_habit_cues(value: str) -> list[str]:
    """从自然语言里抠出“他说什么时这条习惯相关”的短语。

    只做保守的切分/去时间词；抠不出来就返回空，检索仍会退回二字组匹配。
    时间词（早上/每天）不进 cues——时段由 `period` 管，别让“早”既当时间又当线索。
    """
    cues: list[str] = []
    for chunk in re.split(r"[，。；、（）()\[\]【】{}<>《》“”\"'「」/／|]+", str(value or "")):
        chunk = chunk.strip()
        if not chunk:
            continue
        for part in re.split(r"[和及或]", chunk):
            token = _strip_cue_prefixes(part)
            token = _compact_text(token)
            if not (2 <= len(token) <= 8):
                continue
            if any(bad in token for bad in _HABIT_CUE_BAD):
                continue
            if token in _HABIT_TIME_ONLY:
                continue
            if re.fullmatch(r"[0-9一二三四五六七八九十两]+次", token):
                continue
            if token.endswith(("外", "后", "时", "中", "的", "了")):
                continue
            if token not in cues:
                cues.append(token)
            if len(cues) >= 8:
                return cues
    return cues


def _derive_habit_metadata(key: str, value: str) -> dict:
    text = f"{key} {value}".lower()
    habit_type = "interaction" if _HABIT_INTERACTION_RE.search(value or "") else "routine"
    return {
        "type": habit_type,
        "cadence": _derive_habit_cadence(text),
        "period": _derive_habit_period(text),
        "cues": _derive_habit_cues(value),
    }


def _clean_habit_cues(raw: Any) -> list[str]:
    if isinstance(raw, str):
        parts = re.split(r"[，,、;；|/]+", raw)
    elif isinstance(raw, list):
        parts = raw
    else:
        parts = []
    out: list[str] = []
    for part in parts:
        cue = _compact_text(part)[:12]
        if len(cue) < 2 or cue in out:
            continue
        out.append(cue)
        if len(out) >= 8:
            break
    return out


def normalize_habit_metadata(raw: Any, *, key: str = "", value: str = "") -> dict:
    """合并“模型给的结构化字段”和“从旧 value 惰性推导的字段”。

    模型字段优先；缺哪项就用推导值补哪项。返回值永远是一个完整 dict，
    所以新写入的 habit_* 都会带上 type/cadence/period/cues，旧数据则在读取时现推。
    """
    meta = _derive_habit_metadata(key, value)
    if not isinstance(raw, dict):
        return meta
    habit_type = _alias(raw.get("type"), _HABIT_TYPE_ALIASES)
    cadence = _alias(raw.get("cadence"), _HABIT_CADENCE_ALIASES)
    period = _alias(raw.get("period"), _HABIT_PERIOD_ALIASES)
    cues = _clean_habit_cues(raw.get("cues"))
    if habit_type in _HABIT_TYPES:
        meta["type"] = habit_type
    if cadence in _HABIT_CADENCES:
        meta["cadence"] = cadence
    if period in _HABIT_PERIODS:
        meta["period"] = period
    if cues:
        meta["cues"] = cues
    return meta


def _habit_meta(memory: dict) -> dict:
    return normalize_habit_metadata(
        memory.get("habit"),
        key=str(memory.get("key") or ""),
        value=str(memory.get("value") or ""),
    )


def _habit_display_value(value: Any) -> str:
    """把记忆里的“用户…”改成“他…”，方便直接念给模型听。"""
    text = str(value or "").strip().rstrip("。")
    text = re.sub(r"^(?:该)?用户", "他", text)
    if not text.startswith("他"):
        text = "他" + text
    return text


def _habit_effective_period(query: str, now: datetime | None) -> str:
    current = _period_key(now)
    # “晚安/睡了”常发生在 22 点（evening 档），但对夜间习惯应按 night 处理。
    if current in {"evening", "night"} and any(c in query for c in _HABIT_SLEEP_CUES):
        return "night"
    return current


def _habit_greeting(query: str, now: datetime | None) -> bool:
    """这句话是不是在打招呼/报状态——不用“字数少”猜，免得“在吗”也算。"""
    q = str(query or "").strip()
    q_compact = _compact_text(q)
    period = _habit_effective_period(q, now)
    if period == "morning":
        if re.match(r"^早(?:\s|[,，。.!！~～]|$)", q) or q.startswith(_HABIT_MORNING_PREFIXES):
            return True
        if q_compact == "起床" or any(c in q for c in _HABIT_MORNING_STATE_CUES):
            return True
    if period in {"evening", "night"}:
        if any(c in q for c in _HABIT_SLEEP_CUES):
            return True
        if "晚上好" in q:
            return True
    if period == "noon" and any(c in q for c in ("中午好", "午安")):
        return True
    if period == "afternoon" and "下午好" in q:
        return True
    if period == "evening" and "晚上好" in q:
        return True
    return False


def _habit_relevance(query: str, memory: dict) -> float:
    """习惯的话题相关度：先剔掉“每天/今天”这类泛词，避免靠一个泛词蹭上。"""
    q = str(query or "")
    for term in _HABIT_GENERIC_TERMS:
        q = q.replace(term, "|")
    return _relevance(q, memory)


def _habit_cue_hit(query: str, memory: dict, meta: dict) -> bool:
    q = _compact_text(query)
    if not q:
        return False
    for cue in meta.get("cues") or []:
        if len(cue) >= 2 and cue in q:
            return True
    return _habit_relevance(query, memory) > 0


def _habit_mentioned_recently(memory: dict, meta: dict, recent_text: str) -> bool:
    """她最近几轮是不是已经提过这条习惯了——提过就别再塞提示，免得每轮都问。"""
    recent = _compact_text(recent_text)
    if not recent:
        return False
    for cue in meta.get("cues") or []:
        if len(cue) >= 2 and cue in recent:
            return True
    for term in _ngrams(str(memory.get("value") or "")):
        if len(term) < 2 or term in _HABIT_GENERIC_TERMS:
            continue
        if term in recent:
            return True
    return False


def _ritual_matches(memory: dict, query: str) -> bool:
    """固定仪式只在**触发场景**出现时注入。

    value 约定写成「场景：内容」（如「晚安：晚安+喜欢你+爱绿冻+mua」），
    场景那半截按 +、/、逗号等切开；用户消息里出现任一个场景词才注入。
    这样“晚安仪式”不会在白天每条消息里都冒出来。
    """
    value = str(memory.get("value") or "")
    head = re.split(r"[：:]", value, maxsplit=1)[0]
    cues = [t for t in re.split(r"[+＋、,，/|\s]+", head) if t]
    q = query or ""
    return any(c in q for c in cues)


# 档案只决定展示栏目。期限与“近况”使用同一份判定。
_PAST_VALUE_RE = re.compile(r"小时候|以前|曾经|那年|当时|上次")
_BOUNDARY_PREFIXES = ("dislike_", "boundary_", "reject_", "taboo_")


def _pinned(memory: dict) -> bool:
    return (memory.get("temporal_scope") != "past"
            and (memory.get("key") in _ALWAYS_ON_FACT_KEYS
                 or str(memory.get("key") or "").startswith(_BOUNDARY_PREFIXES))
            and lifecycle.deadline(memory) is None)


def _on_topic(m: dict, authored: str, query: str, recent: set[str], now: datetime) -> bool:
    if (m.get("temporal_scope") == "past" and re.search("以前|曾经|过去|当时|之前", authored)
            and any(term in authored for term in _HISTORY_FACT_TERMS.get(m.get("key"), ()))):
        return True
    return _pinned(m) or lifecycle.related(m, authored, query, recent, now)


def _fact_section(memory: dict) -> str:
    """只对本轮可见的事实分栏。"""
    key = str(memory.get("key") or "")
    value = str(memory.get("value") or "")
    if key.startswith("past_event") or (key.startswith("health_") and "好了" in value):
        return "过去"
    if lifecycle.deadline(memory) is not None:
        return "近况"
    if key.startswith(("family_", "pet_")):
        return "家人"
    if key.startswith("health_"):
        return "健康"
    if key.startswith(_BOUNDARY_PREFIXES):
        return "雷区"
    if key.startswith("concern_"):
        return "愿望"
    if key.startswith("shared_"):
        return "共同经历"
    if _PAST_VALUE_RE.search(value):
        return "过去"
    return "生活"


def _value_dup(a: str, b: str, threshold: float = 0.8) -> bool:
    ga, gb = _ngrams(a), _ngrams(b)
    if not ga or not gb:
        return a.strip() == b.strip()
    return len(ga & gb) / min(len(ga), len(gb)) >= threshold


_EVENT_STATUS_ZH = {"ongoing": "进行中", "ended": "已结束", "planned": "计划中"}


def merge_events_into_card(card: str, events: list[dict],
                           budget: int = 900) -> tuple[str, list[dict]]:
    """事件和稳定卡说的是同一件事时，把事件的时间并进卡里，事件本身不再重复注入。

    典型：905 的「表白」既在卡的关系行、又在事件块【你们之间发生过的事】。
    删掉事件会丢时间；两处都留又重复。这里把它并成卡里的一行：
        …用户向灰泽满表白…（2026-11-14，进行中）
    """
    lines = (card or "").split("\n")
    kept: list[dict] = []
    for event in events or []:
        what = str(event.get("what") or "").strip()
        if not what:
            kept.append(event)
            continue
        if event.get("_retrieval_disputed"):
            # 仅调整本轮展示：争议旧事不能通过判重重新变成稳定的当前事实。
            remaining_lines = []
            for line in lines:
                label, separator, body = line.partition("：")
                values = re.split(r"[；;]", body if separator else line)
                remaining = [value for value in values
                             if not (value and _value_dup(what, value, 0.8))]
                if len(remaining) == len(values):
                    remaining_lines.append(line)
                elif any(value.strip() for value in remaining):
                    content = "；".join(remaining)
                    remaining_lines.append(f"{label}{separator}{content}" if separator else content)
            lines = remaining_lines
            kept.append(event)
            continue
        hit = next((i for i, line in enumerate(lines)
                    if line and _value_dup(what, line, 0.8)), None)
        if hit is None:
            kept.append(event)
            continue
        date = str(event.get("date") or "").strip()
        status = _EVENT_STATUS_ZH.get(str(event.get("status") or ""), "")
        tag = "，".join(x for x in (date, status) if x)
        if tag and f"（{tag}）" not in lines[hit]:
            candidate = lines[hit] + f"（{tag}）"
            trial = "\n".join(lines[:hit] + [candidate] + lines[hit + 1:])
            if len(trial) <= budget:
                lines[hit] = candidate
            else:
                kept.append(event)
    return "\n".join(lines), kept


def _authored_clauses(text: str, *, keep_sentence_end: bool = False) -> list[str]:
    splitter = _NAME_CLAUSE_WITH_END if keep_sentence_end else _NAME_CLAUSE
    return [_NAME_HINT_PREFIX.sub("", part.strip()) for part in splitter.split(addressing.author_text(text))
            if part.strip()]


def _literal_name(text: str) -> str:
    return _NAME_SUFFIX.sub("", text.strip()).strip().strip(_NAME_QUOTES).casefold()


def _source_user_excerpt(source: dict | None) -> str:
    if not isinstance(source, dict) or source.get("role") != "user":
        return ""
    return str(source.get("authored_excerpt", source.get("excerpt")) or "")


def _name_fact_rejection(key: str, value: str, source: dict) -> str:
    """按本名、网名、称呼各自的证据核验当前发言者和名字原文。"""
    if not (_NAME_VALUE_OK_RE.fullmatch(value or "") or (
            key in {"online_name", "online_id"} and re.fullmatch(r"[\w·.-]{1,32}", value))):
        return "name_value_not_a_name"
    if any(w in value for w in _NAME_VALUE_BAD_WORDS):
        return "name_value_not_a_name"
    if any(tok in (value or "").lower() for tok in _HER_NAME_TOKENS):
        return "name_looks_like_her_name"
    excerpt = _source_user_excerpt(source)
    clauses = _authored_clauses(excerpt, keep_sentence_end=True)
    if key in {"real_name", "online_name", "online_id"}:
        prefix = _REAL_NAME_PREFIX if key == "real_name" else _ONLINE_NAME_PREFIX
        grounded = False
        for clause in clauses:
            match = prefix.match(clause)
            if not match or clause.endswith(("?", "？")):
                continue
            body = clause[match.end():].rstrip("。！!").strip()
            if body.strip(_NAME_QUOTES).casefold() == value.casefold() or (
                    not body.endswith(("吗", "么", "嘛")) and _literal_name(body) == value.casefold()):
                grounded = True
                break
    else:
        # 兼容已有的自报曾用名和带“外号可以叫”的多称呼说法。
        excerpt = "\n".join(_NAME_HISTORICAL.sub("我叫", c).replace("外号可以叫", "外号叫")
                            for c in clauses if c.rstrip("。！？!?") not in {"我是绿冻", "我是暖冻"})
        grounded = addressing.user_address_matches(excerpt, value)
    return "" if grounded else "name_requires_matching_user_declaration"


def _historical_name_record(memory: dict) -> bool:
    key = memory.get("key")
    if memory.get("kind") != "fact" or key not in _NAME_KEYS:
        return False
    if memory.get("temporal_scope") == "past":
        return True
    clauses = _authored_clauses(_source_user_excerpt(memory.get("source")), keep_sentence_end=True)
    current = [clause for clause in clauses if not _NAME_HISTORICAL.match(clause)]
    return len(current) != len(clauses) and bool(_name_fact_rejection(
        key, str(memory.get("value") or ""), {"role": "user", "excerpt": "\n".join(current)}))


def _address_request_supported(value: str, excerpt: str) -> bool:
    summary = value.strip().rstrip("。！!")
    name = _literal_name(_ADDRESS_VALUE_PREFIX.sub("", summary))
    generic = bool(_ADDRESS_GENERIC_SUMMARY.fullmatch(summary))
    negative = bool(re.search(r"(?:少|别|不要|不用)(?:再|老|总)?(?:叫|喊|称呼)", summary))
    for clause in _authored_clauses(excerpt):
        match = _USER_ADDRESS_CLAUSE.match(clause)
        source_negative = bool(re.search(r"(?:少|别|不要|不用)(?:再|老|总)?(?:叫|喊|称呼)", clause))
        if negative != source_negative:
            continue
        if generic and (_USER_GENERIC_ADDRESS.match(clause) or (
                match and re.fullmatch(r"(?:的)?(?:名字|昵称|外号)", _literal_name(match["term"])))):
            return True
        if match and not generic and name == _literal_name(match["term"]):
            return True
    return False


def _partner_fact_supported(key: str, value: str, excerpt: str) -> bool:
    summary = value.strip().rstrip("。！!")
    summary_status = _PARTNER_STATUS.fullmatch(summary)
    for clause in _authored_clauses(excerpt):
        declared_name = _PARTNER_NAME.fullmatch(clause)
        declared_status = _PARTNER_STATUS.fullmatch(clause) if clause.startswith("我") else None
        if declared_name and key.endswith("_name"):
            if _literal_name(declared_name["name"]) == _literal_name(summary):
                return True
        if declared_status and summary_status:
            same_status = (declared_status["state"] in {"没", "没有"}) == (
                summary_status["state"] in {"没", "没有"})
            if same_status and summary_status["role"] in {declared_status["role"], "对象", "伴侣"}:
                return True
        if not key.endswith("_name") and (declared_name or _PARTNER_ACTIVITY.match(clause)):
            if summary.removeprefix("用户").removeprefix("他").removeprefix("我") == clause.removeprefix("我"):
                return True
    return False


def _identity_grounding_rejection(kind: str, key: str, value: str, source: dict | None) -> str:
    excerpt = _source_user_excerpt(source)
    if kind == "interaction_preference" and key == "self_reference":
        if addressing.self_reference_change(excerpt, _HER_NAME_TOKENS) != ("upsert", value):
            return "self_reference_requires_user_direction"
    if kind == "fact" and key in _NAME_KEYS:
        return _name_fact_rejection(key, value, source)
    if kind == "fact" and key == "her_nickname" and not (
            _NICKNAME_TOKEN.fullmatch(value)
            and (_direct_nickname_use(excerpt, value) or _nickname_named(excerpt, value))):
        return "nickname_needs_user_evidence"
    if kind == "fact" and _PARTNER_KEY.fullmatch(key) and not _partner_fact_supported(key, value, excerpt):
        return "partner_fact_requires_user_declaration"
    if kind == "request" and key == "request_address" and not _address_request_supported(value, excerpt):
        return "address_request_requires_user_direction"
    if kind == "interaction_preference" and key == "address_style" and not any(
            _USER_ADDRESS_CLAUSE.match(clause) or _USER_GENERIC_ADDRESS.match(clause)
            for clause in _authored_clauses(excerpt)):
        return "address_preference_requires_user_direction"
    return ""


def _identity_record_supported(memory: dict) -> bool:
    return not _identity_grounding_rejection(
        str(memory.get("kind") or ""), str(memory.get("key") or ""),
        str(memory.get("value") or ""), memory.get("source"),
    )


def _self_reference(active: list[dict], authored: str) -> str:
    current = next((m["value"] for m in active if m.get("kind") == "interaction_preference"
                    and m.get("key") == "self_reference" and m.get("explicit")), "")
    change = addressing.self_reference_change(authored, _HER_NAME_TOKENS)
    if not change:
        return current
    action, name = change
    if action == "upsert":
        return name
    return "" if name == current else current


def _denied_facts(memories: list[dict], topics: set[str], current: set[str]) -> list[dict]:
    """Only a unique literal subject can identify a fact without a model selection."""
    targets = []
    for topic in topics:
        if topic in _GENERIC_QUERY_TERMS or topic in {"什么事", "这个事", "这件事", "那件事"}:
            continue
        matches = [m for m in memories if m.get("kind") == "fact"
                   and (topic not in current or (m.get("temporal_scope") == "current"
                        and memory_grounding.current_target(topic, m.get("value", ""))))
                   and m.get("key") not in _NAME_KEYS and m.get("key") != "her_nickname"
                   and topic in str(m.get("value") or "")]
        if len(matches) == 1 and matches[0] not in targets:
            targets.append(matches[0])
    return targets


_CORRECTION_CUE = re.compile(
    r"没|从未|不曾|记错|搞错|弄错|说错|不对|有误|不是|并不|不再|记反|纠正|更正|改成|"
    r"撤回|作废|忘掉|忘了|别记|别再记|不要记|删除|删掉"
)


def _fact_text(value: str) -> str:
    """An optional trailing source gloss is not part of the asserted fact."""
    return re.sub(r"\s*[（(][^()（）]*[）)]$", "", value.strip().rstrip("。")).strip()


def _resolve_fact_retraction(raw: dict, active: list[dict], authored: str) -> dict | None:
    """Resolve within this user's active key. Never fall back to a key-wide deletion."""
    key = raw.get("key")
    candidates = [m for m in active if m.get("kind") == "fact" and m.get("key") == key]
    value = str(raw.get("value") or "").strip()
    target = raw.get("target_id")
    if not authored or not candidates or not isinstance(key, str):
        return None
    if key in _NAME_KEYS or key == "her_nickname":
        candidates = [m for m in candidates if m.get("value") == value]
    elif (not _CORRECTION_CUE.search(authored) or re.search(r"[吗么？?][。！!]*$", authored)
          or re.match(r"^(?:他|她|别人|朋友|同学|同事)(?:说|没|从未)", authored)):
        return None
    elif not target:
        exact = [m for m in candidates if m.get("value") == value]
        candidates = exact or [m for m in candidates if value and _fact_text(m["value"]) == _fact_text(value)]
    if target:
        candidates = [m for m in candidates if m.get("id") == target]
    if len(candidates) != 1:
        return None
    original = candidates[0]["value"]
    if target and value != original and not (_ngrams(authored) & _ngrams(original)):
        # A paraphrase must have support in the user's words as well as the selected ID.
        return None
    return {**raw, "value": original}


class ShadowMemoryStore:
    """Validate, consolidate, and inspect Memory V2 shadow state.

    The interface is intentionally small: callers ingest model candidates,
    request a hypothetical context, inspect a user partition, or delete it.
    """

    def __init__(
        self,
        state_file: Path = DEFAULT_STATE_FILE,
        audit_file: Path = DEFAULT_AUDIT_FILE,
        context_budget_chars: int = 700,
    ) -> None:
        self.state_file = Path(state_file)
        self.audit_file = Path(audit_file)
        self.context_budget_chars = max(100, int(context_budget_chars))
        self._lock = threading.Lock()
        self._pending: WeakSet[memory_grounding.PendingObservation] = WeakSet()

    def _empty_state(self) -> dict:
        return {"schema_version": SCHEMA_VERSION, "users": {}}

    def _load(self) -> dict:
        if not self.state_file.exists():
            return self._empty_state()
        try:
            data = json.loads(self.state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return self._empty_state()
        if not isinstance(data, dict) or not isinstance(data.get("users"), dict):
            return self._empty_state()
        return data

    def _save(self, state: dict) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        temp = self.state_file.with_suffix(self.state_file.suffix + ".tmp")
        temp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(self.state_file)

    def _audit(self, entry: dict) -> None:
        self.audit_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.audit_file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _normalize_source(self, source: dict, role: str, now: datetime) -> dict | None:
        if not isinstance(source, dict):
            return None
        session_id = _bounded_text(source.get("session_id"), MAX_SESSION_ID_CHARS)
        if not session_id:
            return None
        observed = _iso(source.get("observed_at")) or now
        raw = source.get("assistant_text") if role == "assistant" else source.get("user_text")
        excerpt = _redact_sensitive_excerpt(_bounded_text(raw, MAX_SOURCE_CHARS))
        if not excerpt:
            return None
        normalized = {
            "role": role,
            "excerpt": excerpt,
            "session_id": session_id,
            "observed_at": observed.isoformat(),
        }
        turn_id = source.get("turn_id")
        if isinstance(turn_id, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,120}", turn_id):
            normalized["turn_id"] = turn_id
        authored_text = source.get("authored_text")
        if role == "user" and isinstance(authored_text, str):
            normalized["authored_excerpt"] = _redact_sensitive_excerpt(
                _bounded_text(authored_text, MAX_SOURCE_CHARS))
        if role == "assistant" and (source.get("delivery_verified") or normalized.get("turn_id")):
            normalized["delivery_verified"] = True
        return normalized

    def _normalize_item(self, item: dict, source: dict, now: datetime) -> tuple[dict | None, str]:
        if not isinstance(item, dict):
            return None, "item_not_object"
        kind = _bounded_text(item.get("kind"), 40)
        key = _bounded_text(item.get("key"), 48)
        value = _bounded_text(item.get("value"), MAX_VALUE_CHARS)
        action = _bounded_text(item.get("action") or "upsert", 16)
        explicit = item.get("explicit")
        confidence = item.get("confidence")
        temporal_scope = _bounded_text(item.get("temporal_scope"), 16)

        if kind not in _KINDS or action not in _ACTIONS:
            return None, "unsupported_kind_or_action"
        if not _KEY_RE.fullmatch(key) or not value:
            return None, "invalid_key_or_value"
        if not isinstance(explicit, bool):
            return None, "explicit_must_be_boolean"
        if not isinstance(confidence, (int, float)) or isinstance(confidence, bool):
            return None, "confidence_must_be_number"
        confidence = float(confidence)
        if not 0.0 <= confidence <= 1.0:
            return None, "confidence_out_of_range"
        if key in _SENSITIVE_KEYS or _contains_sensitive_value(value):
            return None, "sensitive_data_blocked"
        if kind == "fact" and _is_bot_self_fact(key, value):
            return None, "bot_self_fact_blocked"

        default_scope = {
            "fact": "current",
            "interaction_preference": "timeless",
            "commitment": "future",
            "request": "timeless",
        }[kind]
        temporal_scope = temporal_scope or default_scope
        if temporal_scope not in _TEMPORAL_SCOPES:
            return None, "invalid_temporal_scope"
        allowed_scopes = {
            "fact": {"past", "current", "timeless"},
            "interaction_preference": {"current", "timeless"},
            "commitment": {"future", "current"},
            "request": {"current", "timeless"},
        }[kind]
        if temporal_scope not in allowed_scopes:
            return None, "temporal_scope_mismatch"

        request_target = ""
        request_scope = ""
        if kind == "request":
            request_target = _bounded_text(item.get("target"), 20)
            if request_target not in _REQUEST_TARGETS and key.startswith("request_"):
                candidate = key[len("request_"):]
                if candidate in _REQUEST_TARGETS:
                    request_target = candidate
            if request_target not in _REQUEST_TARGETS:
                return None, "invalid_request_target"
            if key != f"request_{request_target}":
                return None, "invalid_request_key"
            request_scope = _bounded_text(item.get("scope") or "standing", 16)
            if request_scope not in _REQUEST_SCOPES:
                return None, "invalid_request_scope"

        valid_for = _bounded_text(item.get("valid_for"), 8).lower()
        if kind == "fact":
            valid_for = lifecycle.normalize_ttl(item.get("valid_for"))
        elif valid_for not in _VALID_FOR_DAYS:
            valid_for = "none"

        role = "assistant" if kind == "commitment" else "user"
        normalized_source = self._normalize_source(source, role, now)
        if normalized_source is None:
            return None, "invalid_source"

        if kind == "fact" and not explicit:
            return None, "inferred_fact_blocked"
        if role == "user" and action != "retract" and "evidence_quote" in item:
            quote = item["evidence_quote"]
            original = source.get("authored_text", source.get("user_text"))
            if not isinstance(quote, str) or not quote or not isinstance(original, str) or quote not in original:
                return None, "invalid_evidence_quote"
            normalized_source["evidence_quote"] = _redact_sensitive_excerpt(_bounded_text(quote, MAX_SOURCE_CHARS))
        if kind == "request" and not explicit:
            return None, "explicit_request_required"
        if action != "retract":
            reason = _identity_grounding_rejection(kind, key, value, normalized_source)
            if reason:
                return None, reason
        if kind == "fact" and key == "her_nickname" and action == "retract":
            excerpt = addressing.author_text(_source_user_excerpt(normalized_source))
            if not _NICKNAME_TOKEN.fullmatch(value) or value not in excerpt or not _NICKNAME_CORRECTION.search(excerpt):
                return None, "nickname_retract_needs_correction"
        if kind == "fact" and key == "her_nickname" and action == "upsert":
            user_excerpt = _source_user_excerpt(normalized_source)
            called = _direct_nickname_use(user_excerpt, value) or _defined_nickname(user_excerpt, value)
            # 曾经用过的称呼是历史依据，同一个人换另一个称呼也能并存。
            temporal_scope = "past"
            valid_for = "none"
        if kind in {"interaction_preference", "fact"}:
            preference_observed_at = _iso(source.get("preference_observed_at"))
            if preference_observed_at is not None:
                normalized_source["observed_at"] = preference_observed_at.isoformat()
        if kind == "interaction_preference":
            if action == "retract" and not explicit:
                return None, "explicit_preference_retraction_required"
            if key == "self_reference":
                if not explicit or (action == "retract" and addressing.self_reference_change(
                        _source_user_excerpt(normalized_source), _HER_NAME_TOKENS) != (action, value)):
                    return None, "self_reference_requires_user_direction"
            elif key not in _PREFERENCE_VALUES and not _is_ritual_key(key):
                return None, "invalid_preference_dimension"
            if key in _PREFERENCE_VALUES and value not in _PREFERENCE_VALUES[key]:
                return None, "invalid_preference_dimension"
            if _is_ritual_key(key) and ("：" not in value and ":" not in value):
                # 固定仪式必须写成「场景：内容」，否则注入时无法按场景触发。
                return None, "ritual_needs_cue"
        if kind == "commitment":
            if item.get("actor") != "assistant" or not explicit:
                return None, "assistant_commitment_required"
            if normalized_source.get("delivery_verified"):
                quote = str(item.get("reply_quote") or "").strip()
                if not quote or quote not in (source.get("assistant_text") or ""):
                    return None, "commitment_needs_delivered_quote"

        due_at = ""
        if kind == "commitment":
            parsed_due = _iso(_bounded_text(item.get("due_at"), 64))
            if parsed_due is not None:
                if parsed_due.tzinfo is not None:
                    parsed_due = parsed_due.astimezone().replace(tzinfo=None)
                due_at = parsed_due.isoformat()

        normalized = {
            "kind": kind,
            "key": key,
            "value": value,
            "action": action,
            "explicit": explicit,
            "confidence": confidence,
            "temporal_scope": temporal_scope,
            "valid_for": valid_for,
            "source": normalized_source,
        }
        if kind == "fact" and key == "her_nickname" and action == "upsert":
            normalized["nickname_used"] = called
            candidate = item.get("nickname_response")
            if isinstance(candidate, dict):
                quote = str(candidate.get("quote") or "").strip()
                assistant_source = self._normalize_source(source, "assistant", now) or {}
                reply = assistant_source.get("excerpt", "")
                response = _nickname_response(
                    _nickname_quote_context(reply, quote), value,
                    named=_nickname_requested(user_excerpt, value), request_text=user_excerpt,
                )
                if response and response["stance"] == candidate.get("stance"):
                    normalized["nickname_response"] = response
        if due_at:
            normalized["due_at"] = due_at
        if kind == "request":
            normalized["target"] = request_target
            normalized["scope"] = request_scope
        # 习惯的结构化字段（2026-10-26）：模型没给就从 value 推导。
        # 不是 key/value 之外的“另存一份事实”，只是把“什么时候相关、怎么触发”变成可检索的字段。
        if kind == "fact" and key.startswith("habit_"):
            normalized["habit"] = normalize_habit_metadata(
                item.get("habit"), key=key, value=value)
        # 栏目名是"什么都能装"的那种 → 打标记（只记不拦，见 _GENERIC_FACT_KEYS 的说明）
        if kind == "fact" and key in _GENERIC_FACT_KEYS:
            normalized["generic_key"] = True
        return normalized, "accepted"

    @staticmethod
    def _memory_id(kind: str, key: str, value: str) -> str:
        raw = f"{kind}\0{key}\0{value}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:20]

    @staticmethod
    def _evidence_id(source: dict) -> str:
        keys = ("role", "turn_id") if source.get("turn_id") else (
            "role", "excerpt", "session_id", "observed_at",
        )
        raw = "\0".join(str(source.get(key) or "") for key in keys).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()[:20]

    def ingest(self, user_id: str, items: list, *, source: dict, now: datetime | None = None) -> list[dict]:
        now = now or datetime.now()
        user_id = _bounded_text(user_id, MAX_USER_ID_CHARS)
        if not user_id or not isinstance(items, list):
            return []

        accepted: list[dict] = []
        with self._lock:
            state = self._load()
            if not isinstance(source, dict):
                return []
            authored = addressing.author_text(str(source.get("authored_text", source.get("user_text")) or ""))
            current = addressing.denied_current_topics(authored)
            topics = addressing.denied_topics(authored) | current
            if not items and not topics and user_id in state["users"]:
                # 这轮什么都没提取到：往下走只会改一个没人读的 updated_at，
                # 却要把**全体用户**的状态文件整份重写一遍——跳过。新用户第一次照旧建档。
                return []
            user = state["users"].setdefault(user_id, {"memories": [], "updated_at": now.isoformat()})
            memories = user.setdefault("memories", [])

            # Resolve against a snapshot before processing replacements in this batch.
            observed = _preference_time(source.get("preference_observed_at") or source.get("observed_at") or now)
            active = [m for m in memories if m.get("kind") == "fact" and self._memory_is_active(m, now)
                      and _preference_observed_at(m) <= observed]
            denied = _denied_facts(active, topics, current)
            direct_topics = {t for t in topics if any(t in str(m.get("value")) for m in active)}
            if not items and topics and not denied:
                return []
            local_retractions = [dict(kind="fact", key=m["key"], value=m["value"], target_id=m["id"],
                                      action="retract", explicit=True, confidence=1.0) for m in denied]
            for index, raw_item in enumerate(local_retractions + items[:20]):
                if isinstance(raw_item, dict) and raw_item.get("kind") == "fact":
                    if raw_item.get("action") == "retract":
                        if index >= len(local_retractions) and direct_topics:
                            # 本轮直接否认仅由唯一匹配执行，模型不能再挑同话题的另一条。
                            continue
                        resolved = _resolve_fact_retraction(raw_item, active, authored)
                        if resolved is None:
                            self._audit({"t": now.isoformat(), "user_id": user_id, "decision": "ignored",
                                         "reason": "unresolved_fact_retraction", "kind": "fact",
                                         "key": _redact_sensitive_excerpt(_bounded_text(raw_item.get("key"), 48))})
                            continue
                        raw_item = resolved
                    elif topics and any(t in str(raw_item.get("value") or "") for t in topics):
                        continue  # The denial itself must not re-create the fact.
                item, reason = self._normalize_item(raw_item, source, now)
                if item is None:
                    self._audit({
                        "t": now.isoformat(), "user_id": user_id,
                        "decision": "rejected", "reason": reason,
                    })
                    continue

                memory_id = self._memory_id(item["kind"], item["key"], item["value"])
                is_preference = item["kind"] == "interaction_preference"
                is_retraction = item["action"] == "retract"
                preference_slot = []
                invalidated_at = now.isoformat()
                retracted_at = ""
                withdrawn_before_write = False
                existing = next((m for m in memories if m.get("id") == memory_id), None)
                if (item["kind"] == "fact" and not is_retraction and existing
                        and existing.get("status") == "superseded"
                        and _preference_time(existing.get("invalidated_at")) >= observed):
                    self._audit({"t": now.isoformat(), "user_id": user_id, "decision": "ignored",
                                 "reason": "stale_fact_observation", "memory_id": memory_id})
                    continue
                if is_preference:
                    preference_slot = [memory for memory in memories
                                       if memory.get("kind") == item["kind"]
                                       and memory.get("key") == item["key"]]
                    invalidated_at = item["source"]["observed_at"]
                    observed_at = _preference_time(invalidated_at)
                    retractions = user.get("preference_retractions") or {}
                    retracted_at = retractions.get(memory_id) or ""
                    if existing and existing.get("status") == "superseded":
                        retracted_at = max(
                            retracted_at, existing.get("invalidated_at") or "", key=_preference_time)
                    withdrawn_before_write = bool(
                        retracted_at and _preference_time(retracted_at) >= observed_at)
                    # 同槽的明确改口按会话轮次处理，撤回只作用于指定值。
                    newer_explicit = item["explicit"] and any(
                        _preference_observed_at(memory) > observed_at
                        for memory in preference_slot
                        if memory.get("explicit")
                        and (not is_retraction or memory.get("value") == item["value"])
                    )
                    if newer_explicit or (withdrawn_before_write and (is_retraction or not item["explicit"])):
                        self._audit({
                            "t": now.isoformat(), "user_id": user_id, "decision": "ignored",
                            "reason": "stale_preference_observation", "key": item["key"],
                        })
                        continue
                    if is_retraction:
                        # 即使被撤回的写入还没有完成，也记住撤回。
                        user.setdefault("preference_retractions", {})[memory_id] = invalidated_at

                if is_retraction:
                    changed = is_preference
                    for memory in memories:
                        if (memory.get("kind") == item["kind"] and memory.get("key") == item["key"]
                                and memory.get("status") not in {"superseded", "expired"}
                                and (not item["value"] or memory.get("value") == item["value"])):
                            memory["status"] = "superseded"
                            if item["kind"] == "fact":
                                memory["retracted"] = True
                            memory["invalidated_at"] = (observed.isoformat() if item["kind"] == "fact"
                                                        else invalidated_at)
                            changed = True
                    self._audit({
                        "t": now.isoformat(), "user_id": user_id,
                        "decision": "retracted" if changed else "ignored",
                        "kind": item["kind"], "key": item["key"], "memory_id": memory_id,
                    })
                    continue

                evidence_id = self._evidence_id(item["source"])
                if existing is None:
                    if item["explicit"] and item["kind"] in {"fact", "interaction_preference", "request"}:
                        status = "confirmed"
                    elif item["kind"] == "commitment":
                        status = "active"
                    else:
                        status = "candidate"
                    existing = {
                        "id": memory_id,
                        "kind": item["kind"],
                        "key": item["key"],
                        "value": item["value"],
                        "status": status,
                        "explicit": item["explicit"],
                        "confidence": item["confidence"],
                        "temporal_scope": item["temporal_scope"],
                        "valid_for": item["valid_for"],
                        "evidence_count": 1,
                        "evidence_ids": [evidence_id],
                        "session_ids": [item["source"]["session_id"]],
                        "session_count": 1,
                        "created_at": now.isoformat(),
                        "last_observed_at": now.isoformat(),
                        "source": item["source"],
                    }
                    if item.get("habit"):
                        existing["habit"] = item["habit"]
                    if item["kind"] == "request":
                        existing["target"] = item.get("target")
                        existing["scope"] = item.get("scope")
                    if item.get("due_at"):
                        existing["due_at"] = item["due_at"]
                    expires_at = (_fact_expires_at(item, now)
                                  or _commitment_expires_at(item, now)
                                  or _request_expires_at(item, now))
                    if expires_at:
                        existing["expires_at"] = expires_at
                    memories.append(existing)
                else:
                    evidence_ids = list(existing.get("evidence_ids") or [])
                    if not evidence_ids and isinstance(existing.get("source"), dict):
                        evidence_ids.append(self._evidence_id(existing["source"]))
                    if evidence_id in evidence_ids:
                        self._audit({
                            "t": now.isoformat(), "user_id": user_id,
                            "decision": "duplicate_evidence",
                            "memory_id": existing["id"],
                        })
                        continue
                    evidence_ids.append(evidence_id)
                    existing["evidence_ids"] = evidence_ids[-50:]
                    existing["evidence_count"] = int(existing.get("evidence_count", 1)) + 1
                    session_ids = list(existing.get("session_ids") or [])
                    if item["source"]["session_id"] not in session_ids:
                        session_ids.append(item["source"]["session_id"])
                    existing["session_ids"] = session_ids[-20:]
                    existing["session_count"] = len(existing["session_ids"])
                    existing["last_observed_at"] = now.isoformat()
                    if item["key"] == "her_nickname" and "nickname_used" not in existing:
                        existing["nickname_used"] = _direct_nickname_use(
                            (existing.get("source") or {}).get("excerpt", ""), existing["value"])
                    # 同值推断可以累计证据，明确偏好的来源仍保留用户原话。
                    if not is_preference or item["explicit"] or not existing.get("explicit"):
                        existing["source"] = item["source"]
                        existing["temporal_scope"] = item["temporal_scope"]
                        existing["valid_for"] = item["valid_for"]
                    existing["confidence"] = max(float(existing.get("confidence", 0)), item["confidence"])
                    if item.get("habit"):
                        # 同一条习惯又被提到：用最新的结构化字段（模型修正/人工补的覆盖旧推导）。
                        existing["habit"] = item["habit"]
                    if item["kind"] == "request":
                        existing["target"] = item.get("target")
                        existing["scope"] = item.get("scope")
                    if item.get("due_at"):
                        if item["due_at"] != existing.get("due_at"):
                            for field in ("reminded_at", "reminder_delivery_state",
                                          "reminder_turn_id", "reminder_missed_at"):
                                existing.pop(field, None)
                        existing["due_at"] = item["due_at"]
                    expires_at = (_fact_expires_at(item, now)
                                  or _commitment_expires_at(item, now)
                                  or _request_expires_at(item, now))
                    if expires_at:
                        existing["expires_at"] = expires_at   # 近况/承诺被再次提到 → 续期
                    elif item["kind"] == "fact":
                        existing.pop("expires_at", None)
                    if item["explicit"]:
                        existing["explicit"] = True
                        existing["status"] = "active" if item["kind"] == "commitment" else "confirmed"
                        if item["kind"] == "fact":
                            existing.pop("retracted", None)
                        if is_preference:
                            existing.pop("invalidated_at", None)
                    elif (is_preference and existing["status"] == "candidate"
                          and existing["evidence_count"] >= 3
                          and existing["session_count"] >= 2
                          and not self._explicit_preferences(preference_slot, now)):
                        existing["status"] = "confirmed"

                if withdrawn_before_write:
                    # 用户曾用这条明确偏好替换更早的值，随后撤回了它。
                    # 即使异步提取在撤回之后才完成，也要保留这次替换。
                    existing["status"] = "superseded"
                    existing["invalidated_at"] = retracted_at

                if "nickname_used" in item:
                    existing["nickname_used"] = item["nickname_used"] or existing.get("nickname_used", False)
                    if response := item.get("nickname_response"):
                        response["observed_at"] = item["source"]["observed_at"]
                        if turn_id := item["source"].get("turn_id"):
                            response["turn_id"] = turn_id
                        responses = {
                            (prior["stance"], prior["scope"]): prior
                            for prior in existing.get("nickname_responses", [])
                        }
                        response_key = (response["stance"], response["scope"])
                        previous = responses.get(response_key, {})
                        if response["observed_at"] >= previous.get("observed_at", ""):
                            responses[response_key] = response
                            existing["nickname_responses"] = list(responses.values())

                # 只有"单值槽"才顶替：偏好（每维度一个值）、temporal_scope=current 的 fact（近况），
                # 以及 `_SINGLE_VALUED_FACT_KEYS` 里那些**天然单值**的键（名字/地点/时区/职业）。
                # `habit_*` 也按单值槽处理（2026-10-26）：一个具体 key 就是一项习惯，
                # 新说法/新频率应顶掉旧的，不能同 key 并存两条。
                # **其余 past / timeless 的 fact 仍累积，不倒旧的**——否则"小时候被霸凌"会被
                # 后来的"高考车祸"顶掉（实测真丢过 3 条）。
                if item["explicit"] and (
                    item["kind"] == "interaction_preference"
                    or item["kind"] == "commitment"   # 同一承诺 key 只留最新一条（旧值顶替）
                    or item["kind"] == "request"      # 同一 target 只留最新一条（请求更新/撤销）
                    or (item["kind"] == "fact" and (
                        item["temporal_scope"] == "current"
                        or item["key"] in _SINGLE_VALUED_FACT_KEYS
                        or item["key"].startswith("habit_")
                    ))
                ):
                    for other in memories:
                        if (other is not existing and other.get("kind") == item["kind"]
                                and other.get("key") == item["key"]
                                and other.get("status") not in {"superseded", "expired"}):
                            other["status"] = "superseded"
                            other["invalidated_at"] = invalidated_at

                accepted.append(json.loads(json.dumps(existing, ensure_ascii=False)))
                record = {
                    "t": now.isoformat(), "user_id": user_id, "decision": "accepted",
                    "memory_id": existing["id"], "kind": existing["kind"],
                    "key": existing["key"], "status": existing["status"],
                }
                if item.get("generic_key"):
                    # 命中"什么都能装"的栏目名。**只记不拦**（2026-10-16）——先攒几天命中率，
                    # 看撞上之后它会不会自己换个具体名字（见 _GENERIC_FACT_KEYS 的说明）。
                    record["generic_key"] = True
                self._audit(record)

            user["updated_at"] = now.isoformat()
            self._save(state)
        return accepted

    def snapshot(self, user_id: str) -> dict:
        with self._lock:
            user = self._load().get("users", {}).get(str(user_id), {})
        if not isinstance(user, dict):
            return {"memories": []}
        result = json.loads(json.dumps(user, ensure_ascii=False))
        result.setdefault("memories", [])
        return result

    def _active_memories(
        self,
        user_id: str,
        *,
        now: datetime | None = None,
        session_id: str | None = None,
    ) -> list[dict]:
        """存活的条目：confirmed/active，且没过 TTL（时效性近况到期就不算）。

        session_id 参数保留仅为兼容旧调用；情绪已搬去会话记忆，这里不再按会话过滤。
        """
        now = now or datetime.now()
        memories = self.snapshot(user_id).get("memories", [])
        active = [memory for memory in memories if self._memory_is_active(memory, now)
                  and _identity_record_supported(memory)
                  and not _historical_name_record(memory)]
        explicit_preferences = self._explicit_preferences(active, now)
        return [memory for memory in active
                if memory.get("kind") != "interaction_preference"
                or explicit_preferences.get(memory.get("key"), memory) is memory]

    @classmethod
    def _explicit_preferences(cls, memories: list[dict], now: datetime) -> dict[str, dict]:
        """按现有偏好维度选明确记录，兼容旧库中同时生效的冲突值。"""
        selected = {}
        for memory in memories:
            if (memory.get("kind") != "interaction_preference" or not memory.get("explicit")
                    or not cls._memory_is_active(memory, now)):
                continue
            key = memory.get("key")
            previous = selected.get(key)
            if previous is None or _preference_observed_at(memory) >= _preference_observed_at(previous):
                selected[key] = memory
        return selected

    def usable_address_records(self, user_id: str, *, now: datetime | None = None) -> list[dict]:
        """有本人口径的当前称呼与长期称呼请求，供称呼预算和用户卡共用。"""
        return [memory for memory in self._active_memories(user_id, now=now)
                if (memory.get("kind") == "fact" and memory.get("key") in _NAME_KEYS)
                or (memory.get("kind") == "request" and memory.get("key") == "request_address")]

    def self_reference_for(self, user_id: str, authored_text: str = "", *,
                           now: datetime | None = None) -> str:
        """Return the private self-name, including a change made in this very turn."""
        return _self_reference(self._active_memories(user_id, now=now), authored_text)

    @staticmethod
    def _memory_is_active(memory: dict, now: datetime) -> bool:
        if memory.get("status") not in {"confirmed", "active"}:
            return False
        if memory.get("kind") == "fact":
            expires = lifecycle.deadline(memory)
            return not memory.get("retracted") and (expires is None or expires > lifecycle.local_time(now))
        expires = _iso(memory.get("expires_at"))
        if expires is None and memory.get("kind") == "commitment":
            # 旧数据按 created_at + TTL 兜底。
            created = _iso(memory.get("created_at"))
            if created is not None:
                expires = created + timedelta(
                    hours=_commitment_ttl_hours(str(memory.get("value") or "")))
        return expires is None or expires > now

    def commitment_history(self, user_id: str, topic: str, *,
                           now: datetime | None = None, limit: int = 2) -> list[dict]:
        """查询历史承诺及其当前状态，空主题才按时间回看。"""
        now = now or datetime.now()
        records = [
            (_relevance(topic, memory), memory)
            for memory in self.snapshot(user_id).get("memories", [])
            if memory.get("kind") == "commitment"
        ]
        records.sort(key=lambda item: (item[0], item[1].get("updated_at") or ""), reverse=True)
        result = []
        for score, memory in records:
            if len(result) >= limit or (topic and not score):
                break
            status = memory.get("status")
            if status in {"active", "confirmed"} and not self._memory_is_active(memory, now):
                status = "expired"
            elif status == "done" and memory.get("reminder_delivery_state") != "sent":
                status = "legacy_done"
            result.append({**memory, "status": status})
        return result

    def history_references(self, user_id: str, topic: str, *,
                           now: datetime | None = None, limit: int = 3) -> list[dict]:
        """找与主题有关的用户侧记忆来源，保留已替换和过期的旧值。"""
        topic = _strip_generic_terms(topic)
        if not _ngrams(topic) or limit <= 0:
            return []
        now = now or datetime.now()
        ranked = []
        memories = [memory for memory in (self.snapshot(user_id).get("memories") or [])
                    if isinstance(memory, dict)]
        explicit_preferences = self._explicit_preferences(memories, now)
        for memory in memories:
            kind = memory.get("kind")
            status = memory.get("status")
            source = memory.get("source")
            if (kind not in {"fact", "interaction_preference", "request"}
                    or memory.get("retracted")
                    or status not in {"confirmed", "active", "superseded", "expired"}
                    or not isinstance(source, dict)
                    or not _identity_record_supported(memory)
                    or source.get("role") != "user"):
                continue
            excerpt = _redact_sensitive_excerpt(_bounded_text(source.get("excerpt"), MAX_SOURCE_CHARS))
            value = _redact_sensitive_excerpt(_bounded_text(memory.get("value"), MAX_VALUE_CHARS))
            if not value:
                continue
            key = memory.get("key", "")
            label = inj.behavior_sentence(key, value) if kind == "interaction_preference" else ""
            if kind == "interaction_preference" and key == "self_reference":
                label = f"灰泽满在这段私聊中的自称是{value}"
            field_hit = kind == "fact" and any(term in topic for term in _HISTORY_FACT_TERMS.get(key, ()))
            score = max(_relevance(topic, {"key": key, "value": value}),
                        0.8 * _relevance(topic, {"value": excerpt}),
                        0.8 * _relevance(topic, {"value": label}),
                        0.65 if field_hit else 0)
            if not score:
                continue
            if status in {"confirmed", "active"}:
                if not self._memory_is_active(memory, now):
                    status = "expired"
                elif (kind == "interaction_preference"
                      and explicit_preferences.get(key, memory) is not memory):
                    status = "superseded"
                else:
                    status = ("past" if memory.get("temporal_scope") == "past"
                              or _historical_name_record(memory) else "current")
            observed_at = _bounded_text(source.get("observed_at") or memory.get("last_observed_at"), 64)
            result = {
                "turn_id": _bounded_text(source.get("turn_id"), 120),
                "text": value,
                "role": "user",
                "excerpt": excerpt,
                "status": status,
                "kind": kind,
                "observed_at": observed_at,
                "explicit": bool(memory.get("explicit")),
            }
            ranked.append((score, observed_at, result))
        ranked.sort(key=lambda candidate: (candidate[0], candidate[1]), reverse=True)
        return [result for _, _, result in ranked[:limit]]

    def due_commitments(self, now: datetime | None = None) -> list[dict]:
        """到点、还没投递过的 commitment（定时提醒的唯一读入口）。

        调度器从 commitment 取提醒内容。收到回执后标为 done，超过补发期限标为 missed。
        """
        now = now or datetime.now()
        if now.tzinfo is not None:
            now = now.astimezone().replace(tzinfo=None)
        out: list[dict] = []
        with self._lock:
            state = self._load()
        for user_id, user in (state.get("users") or {}).items():
            for memory in (user.get("memories") or []):
                if memory.get("kind") != "commitment":
                    continue
                if memory.get("status") != "active" or memory.get("reminded_at"):
                    continue
                due = _iso(memory.get("due_at"))
                if due is None:
                    continue
                if due.tzinfo is not None:
                    due = due.astimezone().replace(tzinfo=None)
                if due <= now:
                    rec = json.loads(json.dumps(memory, ensure_ascii=False))
                    rec["user_id"] = user_id
                    rec["session_id"] = (
                        (memory.get("source") or {}).get("session_id")
                        or (memory.get("session_ids") or [""])[-1]
                    )
                    out.append(rec)
        out.sort(key=lambda m: m.get("due_at") or "")
        return out

    def mark_reminder_delivered(self, user_id: str, memory_id: str,
                                now: datetime | None = None, *, turn_id: str = "") -> bool:
        return self._finish_reminder(user_id, memory_id, now, status="done", turn_id=turn_id)

    def mark_reminder_missed(self, user_id: str, memory_id: str,
                             now: datetime | None = None) -> bool:
        return self._finish_reminder(user_id, memory_id, now, status="missed")

    def _finish_reminder(self, user_id: str, memory_id: str, now: datetime | None, *,
                         status: str, turn_id: str = "") -> bool:
        now = now or datetime.now()
        if now.tzinfo is not None:
            now = now.astimezone().replace(tzinfo=None)
        with self._lock:
            state = self._load()
            user = (state.get("users") or {}).get(str(user_id))
            if not user:
                return False
            for memory in (user.get("memories") or []):
                if memory.get("id") != memory_id or memory.get("kind") != "commitment":
                    continue
                memory["status"] = status
                if status == "done":
                    memory["reminded_at"] = now.isoformat()
                    memory["reminder_delivery_state"] = "sent"
                    if turn_id:
                        memory["reminder_turn_id"] = turn_id
                else:
                    memory["reminder_missed_at"] = now.isoformat()
                user["updated_at"] = now.isoformat()
                self._save(state)
                return True
        return False

    def _select_facts(self, active: list[dict], query: str, *, authored: str | None = None,
                      recent: set[str] | None = None, now: datetime | None = None) -> list[dict]:
        # `habit_*` 单独走 `_preference_lines` 的“固定习惯”段——别混进通用事实里被
        # 名字/地点挤掉，也别让“早上跑操”这种**个人习惯**看起来像全局设定。
        facts = [m for m in active
                 if m.get("kind") == "fact" and m.get("key") != "her_nickname"
                 and not str(m.get("key", "")).startswith("habit_")]
        facts.sort(key=lambda m: (m.get("key") not in _ALWAYS_ON_FACT_KEYS,
                                  -_fact_relevance(query, m)))
        authored = query if authored is None else authored
        now = now or datetime.now()
        return [m for m in facts if _on_topic(m, authored, query, recent or set(), now)][:4]

    def _matching_habits(self, active: list[dict], query: str,
                         *, now: datetime | None = None, limit: int = 2) -> list[dict]:
        """这个用户此刻真正相关的固定习惯（habit_*），按相关度排序。

        2026-10-26 起按结构化字段判断，不再靠“消息短 + value 里有早上”猜：

        - `type=interaction`（表情包/情话/摸摸）**只按他这句话的线索**召回，
          不在晚上把所有互动习惯都翻出来；
        - `type=routine` 且 `cadence=daily`，才可能按“当前时段 + 打招呼/报状态”召回；
        - `cadence=once`（今晚/明天/这次）不是固定习惯，直接跳过；
        - 他刚说“不跑了/取消了/请假了”时，routine 习惯不再追着问；
        - 多条同时相关时按“线索命中 + 时段命中 + 文本重合”排序，不再取文件里第一条。
        """
        q = query or ""
        effective_period = _habit_effective_period(q, now)
        greeting = _habit_greeting(q, now)
        negative = bool(_HABIT_EXCEPTION_RE.search(q))
        scored: list[tuple[float, str, dict]] = []
        for memory in active:
            if (memory.get("kind") != "fact" or memory.get("temporal_scope") == "past"
                    or not str(memory.get("key", "")).startswith("habit_")):
                continue
            meta = _habit_meta(memory)
            if meta.get("cadence") == "once":
                continue
            cue_hit = _habit_cue_hit(q, memory, meta)
            period_hit = (
                meta.get("type") == "routine"
                and meta.get("cadence") == "daily"
                and meta.get("period") not in {"any", "unknown"}
                and meta.get("period") == effective_period
            )
            if not (cue_hit or (period_hit and greeting)):
                continue
            # 否定/例外只压作息类习惯：他说“今天不跑操”，别再问“今天也去吗”。
            # 互动类（例如“今天不摸摸”）不在这里压，避免把真正的互动线索一起吞掉。
            if negative and meta.get("type") == "routine":
                continue
            score = 0.0
            if cue_hit:
                score += 3.0
            if period_hit and greeting:
                score += 2.0
            score += _habit_relevance(q, memory)
            scored.append((score, str(memory.get("last_observed_at") or ""), memory))
        scored.sort(key=lambda pair: (pair[0], pair[1]), reverse=True)
        out: list[dict] = []
        seen: set[str] = set()
        for _, _, memory in scored:
            mid = str(memory.get("id") or memory.get("key"))
            if mid in seen:
                continue
            seen.add(mid)
            out.append(memory)
            if len(out) >= limit:
                break
        return out

    def _preference_lines(self, active: list[dict], query: str,
                          used_out: list | None = None,
                          now: datetime | None = None,
                          include_facts: bool = True, authored_text: str | None = None,
                          recent_bot_text: str = "") -> list[str]:
        """靠前段：相处方式（行为句）+ 话题相关事实 + **当前时段的固定安排**。

        used_out：传入 list 时追加**实际选中注入**的记忆 id（条目级注入轨迹用）。
        预算截断的边界情况可能多记一条（它的前缀仍在提示词里），只做诊断、不做账。
        """
        preferences = [m for m in active if m.get("kind") == "interaction_preference"
                       and m.get("key") != "self_reference"]
        lines: list[str] = []
        pref_lines: list[tuple[str, dict]] = []
        for memory in preferences[:MAX_PREFERENCE_ITEMS]:
            behavior = inj.behavior_sentence(memory.get("key"), memory.get("value"))
            if behavior:
                pref_lines.append((behavior, memory))
            elif _is_ritual_key(str(memory.get("key"))) and _ritual_matches(memory, query):
                pref_lines.append((inj.T("profile", "ritual", value=memory.get("value")), memory))
        if pref_lines:
            lines.append(inj.T("profile", "head"))
            for text, memory in pref_lines:
                lines.append(text)
                if used_out is not None and memory.get("id"):
                    used_out.append(str(memory["id"]))
        now = now or datetime.now()
        authored = addressing.author_text(query if authored_text is None else authored_text)
        recent = lifecycle.topics(recent_bot_text)
        current = addressing.denied_current_topics(authored)
        denied = _denied_facts(active, addressing.denied_topics(authored) | current, current)
        active = [m for m in active if m not in denied and not (
            m.get("kind") == "fact" and memory_grounding.challenged(authored, m.get("value", "")))]
        facts = self._select_facts(active, query, authored=authored, recent=recent, now=now) if include_facts else []
        selected_ids = set()
        if facts:
            rendered = "；".join(
                f"{'过去事实/' if m.get('temporal_scope') == 'past' else ''}{m.get('key')}：{lifecycle.display(m)}"
                for m in facts
            )
            lines.append(inj.T("profile", "fact", rendered=rendered))
            if used_out is not None:
                used_out.extend(str(m["id"]) for m in facts if m.get("id"))
            selected_ids = {str(m.get("id")) for m in facts if m.get("id")}
        # `habit_*` 不在这里注：改由 `build_habit_hint` 放在用户消息前（只对拥有该记忆的用户），
        # 避免和尾部的时段提示重复，也避免把个人习惯混进通用事实。
        # 旧库里没有 habit 元数据的固定作息，只响应问候、提醒和直接话题。
        # 已经按查询/习惯段注入过的不重复（同一件事一轮只说一次）。
        time_facts = [m for m in self._time_facts(active, now=now)
                      if include_facts and str(m.get("id")) not in selected_ids
                      and (_habit_greeting(authored, now) or "忘了" in authored
                           or _fact_relevance(authored, m) > 0)
                      and not lifecycle.topics(m.get("value", "")) & recent
                      and lifecycle.deadline(m) is None
                      and not str(m.get("key", "")).startswith("habit_")]
        if time_facts:
            rendered = "；".join(f"{m.get('key')}：{m.get('value')}" for m in time_facts)
            lines.append(inj.T("profile", "time_fact", rendered=rendered))
            if used_out is not None:
                used_out.extend(str(m["id"]) for m in time_facts if m.get("id"))
        return lines

    def _time_facts(self, active: list[dict], *, now: datetime | None = None,
                    limit: int = 2) -> list[dict]:
        """当前时段对得上的固定事实（最多 2 条）。过去事实不算。"""
        words = _period_words(now)
        out = []
        for memory in active:
            if memory.get("kind") != "fact" or memory.get("temporal_scope") == "past":
                continue
            text = f"{memory.get('key', '')}{memory.get('value', '')}".lower()
            if any(w.lower() in text for w in words):
                out.append(memory)
        return out[:limit]

    def _commitment_lines(self, active: list[dict], query: str,
                          used_out: list | None = None) -> list[str]:
        """中段：未完成约定——别忘、要兑现。used_out 同 `_preference_lines`。"""
        commitments = [m for m in active if m.get("kind") == "commitment" and _relevance(query, m) > 0]
        if not commitments:
            return []
        # 命中多条时先注最相关的；旧实现按存储顺序取前 2 条，会把最旧的那条塞进去。
        commitments.sort(key=lambda m: -_relevance(query, m))
        chosen = commitments[:2]
        if used_out is not None:
            used_out.extend(str(m["id"]) for m in chosen if m.get("id"))
        rendered = "；".join(str(m.get("value")) for m in chosen)
        return [inj.T("commitment", rendered=rendered)]

    def _fit(self, lines: list[str], budget: int) -> str:
        if not lines:
            return ""
        output: list[str] = []
        used = 0
        for line in lines:
            separator = 1 if output else 0
            remaining = budget - used - separator
            if remaining <= 0:
                break
            piece = line[:remaining]
            if piece:
                output.append(piece)
                used += len(piece) + separator
            if len(piece) < len(line):
                break
        return "\n".join(output)

    # ---- 当前状态：稳定卡（2026-11-05） ----
    # 只放“稳定、可替换、每轮知道不亏”的东西：称呼/身份/地点/相处/仪式/兴趣。
    # 事件、当天琐事、情绪不进卡。旧状态不删，靠 status/审计留痕。
    _CARD_ADDRESS_KEYS = {"preferred_name", "address_terms", "nickname",
                          "nickname_called", "name"}
    _CARD_REAL_NAME_KEYS = {"real_name"}
    _CARD_ONLINE_NAME_KEYS = {"online_name", "online_id"}
    _CARD_IDENTITY_KEYS = {"identity", "occupation", "background", "student_status"}
    _CARD_LOCATION_KEYS = {"location", "city", "timezone", "hometown", "school_location"}
    # 与准入共用维度表，新增合法偏好时不会出现“能存、卡片不认识”的缺口。
    _CARD_ATTITUDE_KEYS = set(_PREFERENCE_VALUES)

    def build_state_card(self, user_id: str, *, now: datetime | None = None,
                         query: str = "", authored_text: str | None = None,
                         recent_bot_text: str = "") -> str:
        """常驻身份和相处约束，其余按本轮话题准入。空查询只展示常驻部分。"""
        active = self._active_memories(user_id, now=now)
        if authored_text is None:
            authored_text = query
        current = addressing.denied_current_topics(authored_text)
        denied = _denied_facts(active, addressing.denied_topics(authored_text) | current, current)
        authored = addressing.author_text(authored_text)
        active = [m for m in active if m not in denied and not (
            m.get("kind") == "fact" and memory_grounding.challenged(authored, m.get("value", "")))]
        now_dt = now or datetime.now()
        recent = lifecycle.topics(recent_bot_text)

        def visible(m: dict) -> bool:
            if m.get("kind") != "fact":
                return True
            key = str(m.get("key") or "")
            if key == "her_nickname":
                return False  # 只由 nickname_hint 按称呼方向取证
            return _on_topic(m, authored, query, recent, now_dt)

        # 过去的城市、职业、关系等不能进入对应的当前栏，即使用户直接问到。
        past, current_items = [], []
        for m in active:
            if visible(m):
                is_past = m.get("kind") == "fact" and m.get("temporal_scope") == "past"
                (past if is_past else current_items).append(m)
        active = current_items
        lines: list[tuple[str, bool, float]] = []

        def _score(memory: dict) -> float:
            if not query.strip():
                return 0.0
            if memory.get("kind") == "fact":
                return _fact_relevance(query, memory)
            if memory.get("key") in self._CARD_ATTITUDE_KEYS:
                # 枚举值本身（如 proactive）不携带中文语义；按实际注入的行为句匹配。
                memory = {**memory, "value": inj.behavior_sentence(
                    str(memory.get("key") or ""), str(memory.get("value") or ""))}
            return _relevance(_strip_generic_terms(query), memory)

        def _ranked(items: list[dict]) -> list[dict]:
            # Python 稳定排序保留无查询/同分时原有的栏目内顺序。
            return sorted(items, key=_score, reverse=True) if query.strip() else items

        def _line(label: str, value: str, items: list[dict], *, identity: bool = False) -> None:
            lines.append((inj.T("state", "line", label=label, value=value), identity,
                          max((_score(m) for m in items), default=0.0)))

        def _latest(kind: str, keys: set[str]) -> list[dict]:
            found = [m for m in active if m.get("kind") == kind and m.get("key") in keys]
            found.sort(key=lambda m: str(m.get("last_observed_at") or ""), reverse=True)
            return found

        def _join(items: list[dict], limit: int = 3, width: int = 70) -> str:
            out = []
            for m in _ranked(items)[:limit]:
                value = lifecycle.display(m).strip().rstrip("。；;")
                if value and value not in out:
                    out.append(value[:width])
            return "；".join(out)

        real = _join([m for m in active if m.get("kind") == "fact"
                      and m.get("key") in self._CARD_REAL_NAME_KEYS], limit=2, width=24)
        if real:
            _line("本名", real, [], identity=True)
        online = _join([m for m in active if m.get("kind") == "fact"
                        and m.get("key") in self._CARD_ONLINE_NAME_KEYS], limit=2, width=32)
        if online:
            _line("网名", online, [], identity=True)

        # 称呼允许多个（本名/网名之外的外号）：按 preferred_name → address_terms →
        # nickname → nickname_called 的顺序收集、拆分「、，/」并去重，不再只取最近一条。
        address_terms: list[str] = []
        for key in ("preferred_name", "address_terms", "nickname", "nickname_called", "name"):
            for m in active:
                if m.get("kind") != "fact" or m.get("key") != key:
                    continue
                for part in re.split(r"[、,，/]", str(m.get("value") or "")):
                    part = part.strip().strip("“”\"'")
                    if part and part not in address_terms:
                        address_terms.append(part)
        if address_terms:
            _line("称呼", "、".join(address_terms)[:60], [], identity=True)
        identity = [m for m in active if m.get("kind") == "fact"
                    and m.get("key") in self._CARD_IDENTITY_KEYS]
        identity_text = _join(identity, limit=3, width=50)
        if identity_text:
            _line("身份", identity_text, identity, identity=True)
        location = [m for m in active if m.get("kind") == "fact"
                    and m.get("key") in self._CARD_LOCATION_KEYS]
        location_text = _join(location, limit=2, width=50)
        if location_text:
            _line("地点", location_text, location, identity=True)
        relation = [m for m in active if m.get("kind") == "fact"
                    and str(m.get("key") or "").startswith("relationship_")]
        relation_text = _join(relation, limit=2, width=80)
        if relation_text:
            _line("关系", relation_text, relation)

        # 仅整理已通过时效与话题筛选的记录，不在各栏目另设期限。
        handled_keys = (
            self._CARD_REAL_NAME_KEYS | self._CARD_ONLINE_NAME_KEYS
            | self._CARD_IDENTITY_KEYS | self._CARD_LOCATION_KEYS
            | self._CARD_ATTITUDE_KEYS
            | {"preferred_name", "address_terms", "nickname", "nickname_called",
               "name", "her_nickname"}
        )

        def _rest_facts(*sections: str) -> list[dict]:
            out = []
            for m in active:
                if m.get("kind") != "fact":
                    continue
                key = str(m.get("key") or "")
                if key in handled_keys:
                    continue
                if key.startswith(("relationship_", "ritual_", "interest_", "favorite_")):
                    continue
                section = _fact_section(m)
                if section not in sections:
                    continue
                out.append(m)
            return out

        def _section(label: str, items: list[dict], limit: int = 3, width: int = 70) -> None:
            vals: list[str] = []
            for m in _ranked(items):
                value = lifecycle.display(m).strip().rstrip("。；;")
                if not value or any(_value_dup(value, old) for old in vals):
                    continue
                vals.append(value[:width])
                if len(vals) >= limit:
                    break
            if vals:
                _line(label, "；".join(vals), items)

        _section("家人", _rest_facts("家人"), limit=3, width=60)
        _section("健康", _rest_facts("健康"), limit=2, width=60)
        _section("生活", _rest_facts("生活"), limit=4, width=80)
        _section("愿望", _rest_facts("愿望"), limit=3, width=70)
        _section("共同经历", _rest_facts("共同经历"), limit=2, width=80)

        attitude_items = (_latest("interaction_preference", self._CARD_ATTITUDE_KEYS)
                          + [m for m in active if m.get("kind") == "request"])
        attitude: list[str] = []
        for m in _ranked(attitude_items):
            if m.get("kind") == "interaction_preference":
                sentence = inj.behavior_sentence(str(m.get("key") or ""), str(m.get("value") or ""))
                if sentence:
                    attitude.append(sentence.rstrip("。；;"))
            else:
                value = str(m.get("value") or "").strip().rstrip("。；;")
                if value:
                    attitude.append(value if value.startswith(("他", "希望")) else f"他希望：{value}")
        if attitude:
            _line("相处", "；".join(attitude)[:150], attitude_items)

        rituals = [m for m in active
                   if m.get("kind") == "interaction_preference"
                   and _is_ritual_key(str(m.get("key") or ""))]
        if rituals:
            _line("仪式", _join(rituals, limit=2, width=60), rituals)

        # 固定习惯：放在档案里让她“知道有这回事”；具体这轮要不要问，
        # 由 build_habit_hint 按线索另给一句动作提示。
        habits = [m for m in active if m.get("kind") == "fact"
                  and str(m.get("key") or "").startswith("habit_")]
        habit_vals: list[str] = []
        for m in _ranked(habits):
            value = _habit_display_value(m.get("value"))
            if value and not any(_value_dup(value, old) for old in habit_vals):
                habit_vals.append(value[:60])
        if habit_vals:
            _line("习惯", "；".join(habit_vals[:4])[:130], habits)

        interests = [m for m in active if m.get("kind") == "fact"
                     and (str(m.get("key") or "").startswith("interest_")
                          or str(m.get("key") or "").startswith("favorite_"))]
        interest_text = _join(interests, limit=3, width=40)
        if interest_text:
            _line("兴趣", interest_text, interests)

        _section("雷区", _rest_facts("雷区"), limit=3, width=60)
        _section("过去", past + _rest_facts("过去"), limit=2, width=80)
        _section("近况", _rest_facts("近况"), limit=3, width=80)

        if name := _self_reference(active, authored_text):
            _line("灰泽满在这段私聊中的自称", name, [], identity=True)

        # 身份行保持最前；其余行相关度优先，同分仍沿用默认栏目顺序。
        lines.sort(key=lambda row: (not row[1], -row[2] if not row[1] else 0))
        out, used = [], 0
        for line, _, _ in lines:
            size = len(line) + (1 if out else 0)
            if used + size > 900:
                # 一行过长不代表后面较短的栏目也放不下，继续装其它完整行。
                continue
            out.append(line)
            used += size
        return "\n".join(out)

    def build_preference_context(
        self,
        user_id: str,
        query: str,
        *,
        now: datetime | None = None,
        session_id: str | None = None,
        used_ids: list | None = None,
        include_facts: bool = True,
        authored_text: str | None = None,
        recent_bot_text: str = "",
    ) -> str:
        """靠前注入：相处方式行为句 + 话题相关事实（system，个体适配）。

        used_ids：传入 list 时追加实际注入的记忆 id（条目级注入轨迹用）。
        include_facts=False 用于注入 v3：事实进稳定卡，这里只留相处方式行为句。
        """
        active = self._active_memories(user_id, now=now, session_id=session_id)
        return self._fit(self._preference_lines(active, query or "", used_out=used_ids,
                                                now=now, include_facts=include_facts,
                                                authored_text=authored_text, recent_bot_text=recent_bot_text),
                         PREFERENCE_BUDGET_CHARS)

    def build_ritual_hint(self, user_id: str, query: str, *,
                          now: datetime | None = None) -> str:
        """他这轮说到仪式场景时，给一句**动作提示**（内容在稳定卡的「仪式」行里）。

        为什么不把仪式内容再抄一遍：卡里已经有完整内容，这里只提醒“这轮照做、别漏”。
        这样既不会每天固定触发（只有命中场景词才出现），也不会和卡重复。
        """
        for memory in self._active_memories(user_id, now=now):
            if memory.get("kind") != "interaction_preference":
                continue
            key = str(memory.get("key") or "")
            if not _is_ritual_key(key) or not _ritual_matches(memory, query):
                continue
            head = re.split(r"[：:]", str(memory.get("value") or ""), maxsplit=1)[0]
            scene = next((t for t in re.split(r"[+＋、,，/|\s]+", head) if t), "仪式")
            return inj.T("profile", "ritual_action", scene=scene)
        return ""

    def build_habit_hint(self, user_id: str, query: str,
                         *, now: datetime | None = None,
                         recent_bot_text: str = "") -> str:
        """把“他此刻相关的固定习惯”渲染成**贴近用户消息**的一条提示；没有返回空串。

        为什么单独有它（2026-10-24）：习惯放在靠前的档案里，模型在短问候里经常不看；
        放到用户消息前、并且只对拥有这条习惯的用户出现，才能既生效又不串到别人。
        这不是全局 behaviors——内容完全来自这个用户的 `habit_*` 记忆。

        2026-10-26 起：
        - 只渲染 value（不再把英文 key 念给模型），并把“用户…”改成“他…”；
        - 作息/互动/一次性用不同文案；早间作息才用“今天还照常吗”的说法；
        - `recent_bot_text` 里已经提过这条习惯 → 这轮不再提示，避免连着几轮追问。
        """
        active = self._active_memories(user_id, now=now)
        habits = self._matching_habits(active, query, now=now, limit=1)
        if not habits:
            return ""
        memory = habits[0]
        meta = _habit_meta(memory)
        if (not lifecycle.topics(query) & lifecycle.topics(str(memory.get("value") or ""))
                and _habit_mentioned_recently(memory, meta, recent_bot_text)):
            return ""
        rendered = _habit_display_value(memory.get("value"))
        if meta.get("type") == "interaction":
            key = "habit_hint_interaction"
        elif (meta.get("type") == "routine"
              and meta.get("cadence") == "daily"
              and meta.get("period") == "morning"
              and _period_key(now) == "morning"
              and _habit_greeting(query, now)):
            key = "habit_hint_morning"
        else:
            key = "habit_hint"
        return inj.T("profile", key, rendered=rendered)

    def _nickname_records(self, user_id: str, now: datetime | None = None) -> list[dict]:
        records = [
            m for m in self._active_memories(user_id, now=now)
            if m.get("kind") == "fact" and m.get("key") == "her_nickname"
            and _NICKNAME_TOKEN.fullmatch(str(m.get("value") or ""))
        ]
        return sorted(records, key=lambda m: m.get("last_observed_at") or "", reverse=True)

    def nickname_observations(self, user_id: str, user_msg: str, reply: str,
                              *, now: datetime | None = None) -> list[dict]:
        """短句可以直接记录明确的称呼用法，无需额外模型调用。"""
        known = [m["value"] for m in self._nickname_records(user_id, now)]
        declared = addressing.her_alias_definition(user_msg)
        candidates = list(dict.fromkeys([*known, *_COMMON_HER_ADDRESSES, *([declared] if declared else [])]))
        addressed = [term for term in candidates if _direct_nickname_use(user_msg, term) or term == declared]
        named = [term for term in candidates if _nickname_named(user_msg, term)]
        terms = list(dict.fromkeys([*addressed, *named]))
        # 只有一个称呼时才把明确答复与它绑定，保留她实际说过的范围。
        response = {}
        if len(terms) == 1:
            response = _nickname_response(
                reply.strip(), terms[0], named=_nickname_requested(user_msg, terms[0]), request_text=user_msg)
        observations = []
        for term in terms:
            if term not in addressed and not response:
                continue
            item = {"kind": "fact", "key": "her_nickname", "value": term,
                    "temporal_scope": "past", "explicit": True, "confidence": 1.0}
            if response:
                item["nickname_response"] = response
            observations.append(item)
        return observations

    def nickname_hint(self, user_id: str, user_msg: str, *,
                      history: list[str] | None = None, now: datetime | None = None,
                      matched_terms: list[str] | None = None,
                      source_turn_ids: list[str] | None = None) -> str:
        """召回本轮相关的称呼证据，可用历史补全明确的答应/拒绝追问。"""
        from .memory import _strip_timed

        records = self._nickname_records(user_id, now)
        msg = (user_msg or "").strip()
        list_query = _NICKNAME_LIST_QUERY.search(msg)
        followup = _NICKNAME_FOLLOWUP.fullmatch(msg)
        decision_query = followup or _NICKNAME_DECISION_QUERY.search(msg)
        relevant = [
            m for m in records
            if _direct_nickname_use(msg, m["value"]) or _nickname_named(msg, m["value"])
            or (decision_query and re.search(rf"[「『“\"']{re.escape(m['value'])}[」』”\"']", msg))
        ]
        if not relevant and followup:
            latest_user = next((
                line.removeprefix("用户：").strip() for raw in reversed(history or [])
                if (line := _strip_timed(raw)).startswith("用户：")
            ), "")
            relevant = [m for m in records if _nickname_named(latest_user, m["value"])
                        or _direct_nickname_use(latest_user, m["value"])]

        lines = []
        recalled = records if list_query and not relevant else relevant
        for m in recalled:
            nickname = m["value"]
            used = m.get("nickname_used")
            if used is None:
                used = _direct_nickname_use(_source_user_excerpt(m.get("source")), nickname)
            if list_query and not relevant and not used:
                continue
            if matched_terms is not None:
                matched_terms.append(nickname)
            lines.append(f"用户曾用「{nickname}」称呼你。" if used
                         else f"用户曾提过用「{nickname}」称呼你。")
            # 普通的称呼列表只回答叫过什么，具体称呼或追问才附上她的答复。
            if not list_query or relevant:
                responses = sorted(m.get("nickname_responses", []),
                                   key=lambda r: r["observed_at"], reverse=True)[:3]
                for response in responses:
                    turn_id = response.get("turn_id")
                    if turn_id and source_turn_ids is not None:
                        source_turn_ids.append(turn_id)
                    stance = "同意" if response["stance"] == "accepted" else "拒绝"
                    scope = {"limited": "有限定范围", "standing": "涉及以后",
                             "unspecified": "未说明范围"}[response["scope"]]
                    if response["scope"] == "limited" and _NICKNAME_TIME_LIMIT.search(response["quote"]):
                        scope = "仅当时"
                    origin = "当时的回复" if turn_id else "旧会话记录中的回复"
                    lines[-1] += (f"{response['observed_at'][:10]} {origin}表示{stance}（{scope}），"
                                  f"记录为「{response['quote']}」。")
                if decision_query and not responses:
                    lines[-1] += "这条记忆里没有明确答复的记录。"
            if len(lines) == 5:
                break
        return inj.T("profile", "nickname_hint", evidence="\n".join(lines)) if lines else ""

    def build_commitment_context(
        self,
        user_id: str,
        query: str,
        *,
        now: datetime | None = None,
        session_id: str | None = None,
        used_ids: list | None = None,
    ) -> str:
        """中段注入：未完成约定（system，中段——别忘、要兑现）。used_ids 同 build_preference_context。"""
        active = self._active_memories(user_id, now=now, session_id=session_id)
        return self._fit(self._commitment_lines(active, query or "", used_out=used_ids),
                         COMMITMENT_BUDGET_CHARS)

    def build_request_context(self, user_id: str, *, now: datetime | None = None,
                              used_ids: list | None = None) -> str:
        """长期请求块：用户希望她以后怎么对待自己（频率/方式）。

        只做背景事实，不写“请执行”；频率由输出侧预算配平。request_address 时
        如果名字已存在，顺手带上，避免模型还得猜/调工具。
        """
        active = self._active_memories(user_id, now=now)
        requests = [m for m in active if m.get("kind") == "request"]
        if not requests:
            return ""
        requests.sort(key=lambda m: str(m.get("last_observed_at") or ""), reverse=True)
        chosen, seen = [], set()
        for m in requests:
            key = str(m.get("key") or "")
            if key in seen:
                continue
            seen.add(key)
            chosen.append(m)
            if len(chosen) >= 3:
                break
        name = _request_peer_name(active)
        lines = []
        for m in chosen:
            text = str(m.get("value") or "").strip()
            if not text:
                continue
            if str(m.get("key")) == "request_address" and name:
                text += f"（他叫{name}）"
            lines.append(text)
            if used_ids is not None and m.get("id"):
                used_ids.append(str(m["id"]))
        if not lines:
            return ""
        return inj.T("profile", "request", rendered="；".join(lines))

    def build_context(
        self,
        user_id: str,
        query: str,
        *,
        now: datetime | None = None,
        session_id: str | None = None,
    ) -> str:
        """聚合视图（两段拼接、共享同一预算）——审计/测试用，注入走各自的方法。

        情绪不在这里：它住在会话记忆（`session_memory.mood_note`），跟话题一起 3h 消散。
        """
        active = self._active_memories(user_id, now=now, session_id=session_id)
        question = query or ""
        lines = (
            self._preference_lines(active, question, now=now)
            + self._commitment_lines(active, question)
        )
        return self._fit(lines, self.context_budget_chars)

    def delete_user(self, user_id: str, *, now: datetime | None = None) -> None:
        now = now or datetime.now()
        user_id = _bounded_text(user_id, MAX_USER_ID_CHARS)
        if not user_id:
            return
        with self._lock:
            state = self._load()
            existed = state.get("users", {}).pop(user_id, None) is not None
            self._save(state)
            self._audit({
                "t": now.isoformat(), "user_id": user_id,
                "decision": "deleted" if existed else "delete_noop",
            })


__all__ = [
    "ShadowMemoryStore",
    "DEFAULT_STATE_FILE",
    "DEFAULT_AUDIT_FILE",
    "MEMORY_V2_EXTRACT_PROMPT",
    "shadow_enabled",
    "injection_enabled",
    "parse_extraction_payload",
    "build_extraction_prompt",
    "extract_and_ingest",
]
