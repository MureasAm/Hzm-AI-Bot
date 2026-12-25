# -*- coding: utf-8 -*-
"""主动发言：把"她发了动态/微博"变成"她会主动跟你说的一句话"。

**为什么要这个**：现在抓到新动态，推的是一条**结构化通知**——
「灰泽满刚刚发了动态哦！\n\n动态内容：xxx\n\n<空间链接>」。
那一眼就是机器播报，不像她。人不会这样跟朋友说话，她会随口提一句。

**素材走主链路**：跟聊天**共用** `core.gather_retrieval` + `core.build_message_list`——
人设骨架 / 周表 / 当前时间（含直播状态、天气）/ 名词库 / 偏好 / 核心记忆，全部按这条动态检索一遍。
（原来这里是自己拼的一套：system_prompt + 自己写的规则 + 几条样本——**素材层整层没接**，
输出干巴、没有生活感；用户 2026-09-29 指出"只在一个代码里做了提示词和调用"，就是这个。）

**跟聊天唯一的区别**：没有"用户消息"，这条动态是**她自己发的**。所以
`gather_retrieval(..., is_user_msg=False)`：跳过两个前提不成立的层
（L3 行为 = "用户这句想干嘛"；corpus 判 = "用户是不是在问她这段"），其余照旧。

**两道闸，都只拦"这一句"，原文通知照发**（信息不丢）：
  ① `content_is_clear()`（**开口前**先判断）：内容本身缺信息、单独看不知道在说什么 → 不发。
     典型（2026-09-27 用户报）：她微博写"写不完了"，而直播里说的是"作业写不完了"——
     缺了"写什么"这半边，硬说一句只会说歪或说空。
  ② 生成时的 NULL：模型写着发现**不适合**主动说（纯转发/抽奖/广告/打卡）→ 不发。

**配图也给它看**（`image_paths`）：2026-11-11 起**有图就读**——正文和图是同一件事的两半，
模型要按「正文 + 图里明确看得到的」一起组织这句话；只有图是装饰/看不清时才只按正文说。

**投递**（2026-10-23 用户定）：主动发言生成后只发她那句——语音优先，失败/不适合再发文字；
不再推动态/微博原文，配图随她说的话一起发。`broadcast_proactive` 负责广播：
**同一句话只合成一次 TTS**，再按并发上限并行发给所有目标（300 人时这是关键）。
"""
import asyncio
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from . import reply_evidence
from .constants import THINKING_DISABLED
from .config import (
    log_cache_usage, _get_clients, _get_model_name, extract_chat_content,
    parse_json_block, set_llm_route, get_vision_client, get_flag,
    aux_clients_or, aux_model,   # 辅助链（2026-10-29）
    _get_reply_clients, _get_reply_model, reply_enabled,   # 主回复专用链（2026-11-14）
)
from .reply_style import planning_leak_reason
from .core import gather_retrieval, build_message_list, user_address_name, user_state_card
from .memory import append_bot_message
from ._bridge_common import to_memory_line
from . import repeat_guard
from .vision import describe_image_bytes
from .term_hints import terms_hint_block

# 主动发言的长度上限：私聊里蹦出一大段很出戏
PROACTIVE_REPLY_TRIM = 60

# 有实义字符（字母/数字/汉字；标点、符号、emoji 都不算）——用来确定性地挡掉"..."这类空内容
_CONTENT_CHAR_RE = re.compile(r"\w")

# 原文里的 emoji（她发动态爱带：🌙💤📑🥺😭…）。**不含箭头 2B00-2BFF**——
# "到这个⬇️里面"那种箭头是**指代配图的标记**，不是表情，带进她的话里就成了乱码。
_EMOJI_PAT = re.compile(
    "[\U0001F000-\U0001FAFF☀-➿]"                  # 基础 emoji（1F000+ 表情 / 2600-27BF 杂项符）
    "(?:[️‍][\U0001F000-\U0001FAFF☀-➿]?)*"   # 跟在后面的变体选择符/零宽连接（如 🌡️）
)


def _generation_clients():
    """主动发言生成用哪套客户端：配了 `REPLY_*` 走主回复专用链，否则回退主链。

    这样单测里只打桩 `_get_clients` 也能跑（测试环境没有 REPLY_API_KEY）。
    """
    try:
        if reply_enabled():
            return _get_reply_clients()
    except Exception:
        pass
    return _get_clients()


def _generation_model() -> str:
    try:
        if reply_enabled():
            return _get_reply_model()
    except Exception:
        pass
    return _get_model_name()


def ensure_trailing_emoji(reply: str, source: str) -> str:
    """把她原文里的 emoji 放到这句话**结尾**（原文有才加）。

    **确定性做法，不走提示词**：她的聊天样本里一个 emoji 都没有（那批是直播口语
    转写，说话打不出 emoji），光靠提示词她基本不会主动用；而"照抄原文那一个"
    本来就是确定的，不需要模型判断。取原文**第一个** emoji（通常跟主句绑在一起；
    结尾那个往往是链接/标签的符号，如 "📦…🔗"）。已经出现过就不重复加。
    """
    emojis = _EMOJI_PAT.findall(source or "")
    if not emojis:
        return reply
    tail = emojis[0]
    if not reply or tail in reply:
        return reply
    return f"{reply}{tail}"

# 内容里**指向配图**的说法（"到这个⬇️里面"、"图里那个"）。
# 只有出现这些才去读配图：① 别的动态里图片跟正文没关系，描述它等于往上下文里塞噪声
# （实测会干扰：条件2 有 2/8 把点名的游戏名泛化成了"游戏"）；
# ② 读图要调一次视觉模型，没必要每次动态都花。
_REFERS_TO_IMAGE_RE = re.compile(r"⬇|⬆|👇|👆|↓|↑|图里|图片里|配图|下图|上图|这个图")

# ⚠️ **这版删掉了所有"正例"**（2026-10-14，用户报了三类怪句后实测复现）：
# 原来 prompt 里写着两条当作范例的句子——"睡了，你也早点睡"（配"晚安"内容）和
# "明天来玩啊，别迟到"（配"几点播"内容）。**模型把它们当标准答案逐字抄了**：
#   动态"晚安🌙" → 她说"睡了，你也早点睡🌙"（每次晚安都一样）
#   动态"明天18:00播吧" → 她说"明天18:00来玩啊，别迟到"（每次通知开播都带"来玩X"）
# 拿真实动态真跑 10 条复现过（`scripts/proactive_ab.py`）。**而且加了更多正例会更糟**：
# 用户 2026-10-14 提的"不好的话就多加几条正例候选"那一版，模型直接把新例句原样吐了出来
# 两次（"不是，这早饭也太万圣节了"／"行，21:30，别又说灰泽满鸽"）——A/B/C 三版对照见
# `历史/交接文档.md`。结论：**范例一旦写进提示词，就是被复读的样本**（黄金律 1 的另一面：
# 要么放数据层，要么只写"要什么口气"，别写"该说哪句话"）。改这条 prompt 时**别再往里加例句**。
#
# ⚠️ **任务定义 = 把内容"换成私聊口气讲一遍"**（用户 2026-10-14 明确）：
# 发两条是有意的——① 原文通知（机器口吻，信息兜底）② 这句（同样的信息，她的私聊口气）。
# 所以这句**该复述内容**，**不该是对内容的评论/回应**。
# 我一度把它改成"不用复述、补一句反应"，被用户否掉了（"都九点半了才通知到位"那种就是错的）。
#
# ⚠️ 另一处别再犯的错：**"冒出来的时间"不一定是编的**。主动发言这条路会注入
# 【当前时间】（含澳洲当地时间，见 `context_probe`），所以"这个点还没睡""都两点了"
# 是**引用真事实**。我曾把"凌晨两点还没睡的"当成编造写进 prompt（2026-10-14 当天发现并撤回）。
#
# ⚠️ **"别补内容里没有的"被读成了"什么也别多说"**（2026-10-30 用户提）：
# 动态只写了道晚安那种一个状态词，那一句就被压成了同一个词——**等于把原文又发了一遍**，
# 既没告诉绿冻她接下来干嘛，也不像在跟人说话。根子是上面那条"内容没写的一个字别补"太绝对，
# 模型于是连"道晚安 = 要睡了"这种**原文本身就暗示的意思**都不敢说。
# 现在补了一条：状态类内容要**说成人话**（她接下来做什么、跟绿冻什么关系），
# 同时把"私聊用'你'"也写进去（之前冒出过"大家晚安"——**这是对一个人说话**）。
# ⚠️ 仍然**不许写例句**：试过把想要的句子写进规则，模型就逐字吐出来（见上面 2026-10-14 那条）。
# 改动前后的对照跑在 `outputs/_proactive_ab2.py`（5 条动态 × 2 次采样）。
#
# ⚠️ **"内容里夹了个看不懂的词"要单独规定**（2026-10-30 用户给的真实动态）：
# 那条动态是「晚安晚安 哇星露谷」（她那晚在播星露谷，所以发了这么一句道别），
# 生成成了「晚安，灰泽满去玩星露谷了」——**"哇星露谷"只是个感叹名词，模型却替它补了"去玩"**。
# 根因：上面"有用的东西必须说出来"那条在逼它把每个词都说成一个动作。
# 现在写成：**说不清的那个词只丢它自己，确认得了的部分照常说**（哪怕只剩一句道别）；
# 并且明说**含糊不构成 NULL 的理由**——第一版没写这句，模型把整条判成不适合、直接不发。
# 实测（gemini-2.5-lite，6 条 × 3 次）：那条原文 3/3 只说了道晚安、一个"星露谷"都没提。
# ⚠️ **两层转换：粉丝视角理解公开动态 → 人设转成私聊告诉绿冻**（2026-12-24 瘦身重整）：
# 旧版提示词堆了十几条规则（每条都来自真实翻车），2026-12-24 用户提出"太臃肿、被限制住"，
# 经真实动态多轮对照（10 条 × 3 次）后收敛成这一版：
#   · 先以直播间粉丝的视角判断动态类型（直播通知 / 生活分享 / 晚安状态），理解她想让大家知道什么；
#   · 再用人设转成私聊里告诉绿冻的一句话；
#   · 原文没写的不补；信息不足（如「写完了…终于写完了…」）时允许照抄原文或输出 NULL，不硬编具体事；
#   · 禁止第三人称播报、时间换算、平台词、配图混讲等仍各保留一句。
# 历史教训（别再退回）：
#   · 2026-10-14：往 prompt 写"正例"会被逐字抄（见上面注释）。
#   · 2026-10-11：「10分钟后来玩」被换算成「十点后」。
#   · 2026-12-17：「明天。。再见。。」被续写成「明天再聊啦，灰泽满这会儿先不说了。」
#     ——把公开动态当成对绿冻说的私聊台词；所以有了开头的"粉丝视角 + 公开动态"框定。
#   · 2026-12-24：「写完了…终于写完了…」被编成「《乌色月》的稿子」——信息不足宁可照抄/NULL。
#   · 2026-12-24 复测：「日记碎片+1…」只丢出引文「善良的活着吧」、漏了"她好奇当时为什么写下这句"这个主体；
#     「零食…蒸蒸日上」被说成「零食店/那家店」（原文没有"店"）；「每日冻态更新（削皮器）+附一则通知」
#     只留了大扫除和直播时间，把主内容削皮器整段丢掉。→ 补了"先说主体""多块内容都带到""别换对象"。
#     同日回归：「明天。。再见。。」偶被脑补成"不播啦"，零食偶变成"零食店"，私聊冒"大家"——补了短告别窄规则和"私聊对一个人说"。
#     第三轮：用户指出零食仍被加了评价/程度（"真心不好吃""味道真的一般"）——收紧为"只按原句意思换说法，只能概括/省略，不能新增信息"，并要求写完逐项核对原句。
#
# 2026-12-24 起拆成两段调用：
#   ① 理解层（PROACTIVE_UNDERSTAND_PROMPT，粉丝视角，摘录式）：输出结构化要点，要点必须带原话依据；
#      unknowns 列未知、unclear 标信息不足（unclear 直接退回原文通知，不调表达层）。
#   ② 表达层（PROACTIVE_PROMPT）：人设 + 理解层要点 → 私聊一句；逐人个性化时再把用户记忆卡
#      （称呼/相处/仪式等）注进表达层，代替之前"只替换你/绿冻"的确定性称呼替换。
PROACTIVE_UNDERSTAND_PROMPT = """你是灰泽满直播间的粉丝，刚看到她发的一条动态/微博。只做**摘录式理解**，只输出 JSON：
{
  "type": "直播通知 / 生活分享 / 晚安告别 / 其他",
  "subject": "这条动态的主体：她在分享或通知什么（一句话，尽量用原句里的词）",
  "points": [{"text": "要点", "quote": "原句里对应的原话片段"}],
  "quotes": ["需要原样保留的短引文，没有就空数组"],
  "unknowns": ["原句没说清、不能确定的地方，没有就空数组"],
  "unclear": false
}
硬规则：
- 每一条 points 都必须带 quote，quote 必须是原句里原样出现的片段；找不到原话依据的，不要写进 points。
- 不推测、不补充、不换词：原文说“零食”就写“零食”，不写成“零食店”；原文只说“写完了”就别猜写的是什么。
- 拿不准或原句没说的，写进 unknowns，不要替它补全。
- points 的 text 只能用原句已有的词重组，不引入原句没有的名词/动作（原文只说"写完了"，就别写成"完成了书写任务/作业/稿子"）。
- 原句缺了"写什么/做什么/什么东西/去哪儿"这半边、单独看不懂在说什么时，unclear 必须为 true；subject/points 只摘原话，不猜对象。
- 原句里自己提出的疑问、感慨、想知道的事也是原文内容，要带原话写进 points（别当成未知丢掉）；unknowns 只放原句确实没交代的背景细节。
- 主语写“灰泽满”，不要用“她/我”。
- 如果信息不足、单独看不懂在说什么，unclear 设为 true。

【原句】
{content}
{image_block}"""


PROACTIVE_PROMPT = """你刚在网上（面向粉丝/观众）发了一条公开动态。下面有原句和粉丝的视角整理出的要点。现在用你平时在私聊里跟绿冻说话的口气，把这件事顺口告诉他。只写你会发给他的那一句话。

要求：
- 就一句话，短，像 QQ 私聊随手打的
- 直接告诉他这件事，不是对它的评论、感想或回应；别像播报（别用"刚发了条动态/刚发了句……"这种话）
- 只能按原句和要点换个说法：可以概括、省略次要细节，原句/要点没写的东西一个字也别补；看不懂、信息不足时，可以原样照抄原文，或者干脆不说（输出 NULL），不为改写硬编内容（不知道她在说什么，就别替她补成某件具体的事）
- 把要点里的主体和主要信息简短带到，别只丢一句引文，也别漏掉分享或通知的任意一块；一条里好几块内容，每块的核心都简短带到
- 别脑补：短告别（"明天见""晚安"这类）就按告别本身说，别替她补不播、休息、改期之类的原因或安排；写完对照原句核对一遍，每个名词、动作、评价、程度词都要能在原句里找到依据，多出来的删掉
- 原文是什么就说什么，别换成相近但不同的东西（原文说"零食"就还是零食，不是"零食店"）；哪个东西怎么样也别安错对象；别加原文没有的程度词/强调词（"真的""特别""实在""真心"这类）
- 时间"照原文的说法搬"，别自己改、别换算成几点（原文说"10分钟"就说"10分钟"，说"18:00"就说"18:00"）
- 这是私聊，对绿冻一个人说话：话里称呼对方用"你"，别用"大家/各位/朋友们"（原句里在说别人时照原句说）；别贴链接，别提"B站/微博/动态"这些平台词
- 提到自己时按人设里的自称来（system_prompt 的【自我称呼】：灰泽满）
- 有配图时，正文和配图一起看，但别把正文和配图两件事揉成一件，拿不准就只挑一件说；图片看不清或跟正文对不上时，只按正文说。内容里夹着看不明白的词，只丢那个词，别替它补动作或评价，能确认的部分照常说
- 如果这条不适合拿来主动找他聊（纯转发、抽奖、广告、打卡签到，或者信息不足说不清），只输出 NULL

只输出这句话本身（或 NULL），不要引号、不要任何前缀解释。

【原句（来源：{source}）】
{content}
【粉丝的视角要点】
{understanding}
{image_block}"""


# 开口前的第一道闸：这条内容**说不说得清**？
# 用户 2026-09-27 提：她微博写"写不完了"（直播里说的是"作业写不完了"），
# 单独看这句连"写什么"都不知道——硬说一句只会说歪或说空，不如不说。
# 注意判据只拦"缺信息"，不拦"短"——"晚安，明天见""今天好累"这种短但完整的照样能开口。
PROACTIVE_JUDGE_PROMPT = """灰泽满刚在网上发了条内容，粉丝会在私聊里收到一条"她发了什么"的原文通知，
另外她还打算**顺口跟粉丝说一句**这件事。

判断：**这条内容够不够撑起她顺口说的那一句？**

只有一种情况要拦下来——**内容本身缺了关键信息，单独看不知道在说什么**：
- 缺了"做什么/什么东西/去哪儿"这半边（如"写不完了"——写什么？"到了"——到哪了？"那个真好用"——哪个？）
- 只有半句话、一个词、一个符号、纯表情

⚠️ 必须区分**"短"和"缺"**：
- "晚安，明天见"、"今天好累"、"直播推迟到九点" → **短但完整，不拦**
- "写不完了"、"到了"、"还是不行" → **缺关键信息，拦**

⚠️ 拿不准就**放行**（够=true）——她少说一句没人发现，但把每条都拦下来等于这个功能没了。

只输出 JSON：{{"enough": true 或 false, "why": "不超过20字"}}

【这条内容】
{content}"""


def proactive_enabled() -> bool:
    """环境变量 PROACTIVE=0 可整体关掉（退回原来的通知模板），缺省开。"""
    return os.environ.get("PROACTIVE", "1") != "0"


def judge_enabled() -> bool:
    """环境变量 PROACTIVE_JUDGE=0 可关掉开口前的"说不说得清"判断，缺省开。"""
    return os.environ.get("PROACTIVE_JUDGE", "1") != "0"


def memory_enabled() -> bool:
    """环境变量 PROACTIVE_MEMORY=0 可关掉逐人记忆表达（退回确定性称呼替换），缺省开。"""
    return get_flag("PROACTIVE_MEMORY", "1").strip().lower() not in ("0", "false", "no", "off")


def understanding_aux_enabled() -> bool:
    """PROACTIVE_UNDERSTAND_AUX=0 可让理解层回到 REPLY 链；缺省用免费 AUX 模型池。"""
    return get_flag("PROACTIVE_UNDERSTAND_AUX", "1").strip().lower() not in ("0", "false", "no", "off")


def _understanding_clients():
    """理解层（粉丝视角摘录）用的客户端与模型名。

    默认走免费 AUX 模型池；表达层（真正给用户看的那句话）仍固定走 REPLY 链——
    辅助池模型较弱，只用于结构化理解，不直接产出对外文本。AUX 不可用时回退 REPLY。
    """
    if understanding_aux_enabled():
        try:
            aux_client, _ = aux_clients_or(_get_clients)
            return aux_client, aux_model(_get_model_name())
        except Exception:
            pass
    client, _ = _generation_clients()
    return client, _generation_model()


async def content_is_clear(aux_client, text: str) -> bool:
    """这条内容够不够撑起一句主动搭话？（"写不完了"这种说不清的拦下来）

    **失败一律放行（True）**：和接话门同一个兜底方向——"该说时不说"比"多说一句"
    难发现得多。而且判官挂了时，紧接着的生成调用多半也会挂（同一个客户端），
    实际结果是退回"只发原文通知"，不会出洋相。

    ⚠️ 2026-10-30 试过让它顺带拆出"看得懂的那部分"再喂给生成，**三版都失败**：
    让它输出 usable → 原样抄回整条；让它输出要删的字 → 删过头（把"好好看的剧求继续看"、"今天"都删了）；
    改问事后"这句有没有把碎片编成事" → gemini 判反、deepseek 全判 true。
    结论：这种"哪几个字凑不成句"的粒度，两个模型都给不出稳定答案，**别再往回加**。
    """
    text = (text or "").strip()
    # 纯标点/纯符号/纯表情（"..."、"。。。"、"😭"）没有实义内容——**确定性拦掉，不调 LLM**：
    # 能确定的事别多一次判错的机会（同 group_gate 里"点名了她"那条）。
    # 实测（2026-09-27）：交给 LLM 判时，"..." 会被判成"够"。
    # 注意这条在 judge_enabled() **之前**——它不是"判断"，是"这里没有内容"，
    # 所以 PROACTIVE_JUDGE=0 也拦。
    if not _CONTENT_CHAR_RE.search(text):
        print("[主动发言] 内容没有实义（纯符号/纯表情），不发这句")
        return False
    if not judge_enabled():
        return True
    prompt = PROACTIVE_JUDGE_PROMPT.format(content=text)
    prompt += terms_hint_block(text, max_terms=2, max_chars=200)
    try:
        resp = await aux_client.chat.completions.create(
            model=aux_model(_get_model_name()),
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=200,
            **THINKING_DISABLED,
        )
        log_cache_usage(resp, "主动发言")
        data = parse_json_block(extract_chat_content(resp))
        enough = bool(data.get("enough"))
        why = str(data.get("why") or "")[:25]
        if not enough:
            print(f"[主动发言] 内容说不清，不发这句（{why}）")
        return enough
    except Exception as e:
        print(f"⚠️ 主动发言'说不说得清'判断失败（放行=发）: {e}")
        return True


async def _describe_first_image(vision_client, image_paths) -> str:
    """第一张配图的视觉描述：给主动发言提供「图里有什么」；失败返回空串。

    **只描述、不判断**：这里不管内容对不对，只把图里有什么说清楚。
    2026-11-11 起不再等正文出现「⬇️/这个」才读——正文和图一起进提示词，
    否则正文只有一句、真正看点全在配图里的动态，她会说得干巴巴或说歪。

    不抛异常（与调用方并行跑，抛了会连累整条生成）。
    """
    if not image_paths:
        return ""
    try:
        data = Path(image_paths[0]).read_bytes()
        return await describe_image_bytes(vision_client, data)
    except Exception as e:
        print(f"⚠️ 主动发言：配图描述失败（照常生成）: {e}")
        return ""


_PERSONALIZE_TOKEN_RE = re.compile(r"你们|您们|绿冻们|你|绿冻|您")


def personalize_message(text: str, name: str) -> str:
    """把主动消息里指代收件人的“你/绿冻”换成记忆里的称呼。

    只做字符串替换、不调模型：动态本身是面向所有人的，绝大多数句子不需要改写；
    复数“你们/绿冻们”保持不动（避免出现“小明们”这种怪句）。没有称呼时原样返回。
    """
    name = (name or "").strip()
    if not text or not name or name in {"你", "您"}:
        return text
    return _PERSONALIZE_TOKEN_RE.sub(
        lambda m: m.group(0) if m.group(0).endswith("们") else name, text)


@dataclass
class ProactiveDraft:
    """一次动态的理解结果 + 检索素材，供基线和逐人记忆表达复用。"""

    content: str
    source: str
    understanding: str
    image_block: str = ""
    fused_items: list = field(default_factory=list)
    preference_items: list = field(default_factory=list)
    core_stories: list = field(default_factory=list)


class ProactiveText(str):
    """带 draft 的字符串：对外仍是普通 str，广播时可据此做逐人记忆表达。"""

    draft: ProactiveDraft | None = None

    def __new__(cls, value: str, draft: ProactiveDraft | None = None):
        obj = super().__new__(cls, value)
        obj.draft = draft
        return obj


def _understanding_from_raw(raw: str) -> dict | None:
    try:
        data = parse_json_block(raw or "")
        if isinstance(data, dict) and ("subject" in data or "points" in data):
            return data
    except Exception:
        pass
    return None


def _parse_understanding(raw: str, content: str) -> dict:
    data = _understanding_from_raw(raw)
    if data is not None:
        return data
    # 兼容测试桩/模型输出不是 JSON：退化成只含主体的最小结构
    return {"type": "", "subject": (content or "")[:120], "points": [],
            "quotes": [], "unknowns": [], "unclear": False}


def _format_understanding(d: dict) -> str:
    lines = [f"类别：{d.get('type', '')}", f"主体：{d.get('subject', '')}"]
    pts = d.get("points") or []
    if pts:
        lines.append("要点：")
        for p in pts:
            if isinstance(p, dict):
                text = str(p.get("text") or "").strip()
                quote = str(p.get("quote") or "").strip()
                if text:
                    lines.append(f"- {text}（原话：{quote}）" if quote else f"- {text}")
            elif str(p).strip():
                lines.append(f"- {p}")
    quotes = d.get("quotes") or []
    if quotes:
        lines.append("引文：")
        lines += [f"- {q}" for q in quotes if str(q).strip()]
    unknowns = d.get("unknowns") or []
    if unknowns:
        lines.append("未知（原句没说，不要补）：")
        lines += [f"- {u}" for u in unknowns if str(u).strip()]
    if d.get("unclear"):
        lines.append("信息不足：原句不足以确定在说什么，不要编内容；可以照抄原句或输出 NULL。")
    return "\n".join(lines)


_MEMORY_NOTE = (
    "\n【你记得的关于这位绿冻的信息】\n{card}\n"
    "（可以自然地用上——比如称呼、他知道的事、你们的相处方式；用不上就别硬塞，"
    "也不要编造记忆里没有的信息，更不要为了个性化而补充动态里没有的内容。）\n"
)


async def _understand_dynamic(client, model: str, content: str,
                              image_block: str = "") -> dict | None:
    prompt = (PROACTIVE_UNDERSTAND_PROMPT
              .replace("{content}", content)
              .replace("{image_block}", image_block))
    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是灰泽满直播间的粉丝，客观、忠实地理解她发的内容。"},
            {"role": "user", "content": prompt},
        ],
        temperature=0, max_tokens=500, **THINKING_DISABLED,
    )
    log_cache_usage(resp, "主动理解")
    data = _understanding_from_raw(extract_chat_content(resp))
    if data is None:
        print("[主动发言] 理解层输出无法解析为 JSON")
    return data


def _expression_prompt(draft: ProactiveDraft, memory_card: str = "") -> str:
    prompt = PROACTIVE_PROMPT.format(
        source=draft.source, content=draft.content,
        understanding=draft.understanding, image_block=draft.image_block,
    )
    if memory_card:
        prompt = prompt.replace(
            "只输出这句话本身",
            _MEMORY_NOTE.format(card=memory_card) + "\n只输出这句话本身", 1,
        )
    return prompt


def _expression_messages(draft: ProactiveDraft, prompt: str) -> list:
    return build_message_list(
        prompt, draft.fused_items, [],
        preference_items=draft.preference_items,
        core_stories=draft.core_stories,
    )


async def _generate_expression(client, draft: ProactiveDraft,
                               memory_card: str = "", *,
                               base_messages: list | None = None) -> str | None:
    prompt = _expression_prompt(draft, memory_card)
    if memory_card and base_messages:
        # 系统块在基线与逐人之间相同，只替换最后一条 user 消息——
        # 避免每张卡重新跑一遍 build_message_list（72 次同步构建会卡住事件循环）。
        messages = list(base_messages)
        messages[-1] = {**messages[-1], "content": prompt}
    else:
        messages = _expression_messages(draft, prompt)
    resp = await client.chat.completions.create(
        model=_generation_model(),
        messages=messages,
        temperature=0.9,
        max_tokens=240,
        **THINKING_DISABLED,
    )
    log_cache_usage(resp, "主动记忆表达" if memory_card else "主动发言")
    out = extract_chat_content(resp).strip().strip('"').strip("“”")
    if not out or out.upper().startswith("NULL"):
        print("[主动发言] 判定不适合主动说")
        return None
    if planning_leak_reason(out):
        print("[主动发言] 检测到规划/旁白，丢弃这一句")
        return None
    out = out.split("\n")[0].strip()
    if not out:
        return None
    return ensure_trailing_emoji(out, draft.content)


_MEMORY_ANCHOR_STOP = {
    "用户", "自己", "灰泽满", "称呼", "仪式", "晚安", "早安", "每天", "以后",
    "一起", "一下", "要睡", "睡觉", "睡前", "好梦", "准备", "说的",
}


def _card_eligible_for_memory(card: str) -> bool:
    """只有含称呼/自称/仪式的高价值卡才值得逐人调模型。

    纯地点、身份、相处偏好卡在主动短句里几乎不会被用到，只会多一次调用和 TTS。
    """
    for ln in (card or "").splitlines():
        if ln.startswith("称呼：") or ln.startswith("仪式：") or "自称：" in ln:
            return True
    return False


def _memory_anchors(card: str) -> set[str]:
    anchors: set[str] = set()
    for ln in (card or "").splitlines():
        if ln.startswith("称呼："):
            for part in re.split(r"[、,，/]", ln[len("称呼："):]):
                p = part.strip()
                if p:
                    anchors.add(p)
        elif "自称：" in ln:
            v = ln.split("自称：", 1)[1].strip()
            if v:
                anchors.add(v)
        elif ln.startswith("仪式："):
            v = ln[len("仪式："):]
            for w in re.findall(r"[A-Za-z]{2,}", v):
                anchors.add(w.lower())
            clean = re.sub(r"[^\u4e00-\u9fff0-9A-Za-z]", "", v)
            for i in range(len(clean) - 1):
                bg = clean[i:i + 2]
                if bg not in _MEMORY_ANCHOR_STOP:
                    anchors.add(bg.lower())
    return anchors


def _meaningful_personalization(out: str, base: str, card: str) -> bool:
    """生成句里真的用到了记忆锚点（且基线里没有）才采用，否则复用基线。"""
    out_s, base_s = (out or "").strip(), (base or "").strip()
    if not out_s or out_s == base_s:
        return False
    out_l, base_l = out_s.lower(), base_s.lower()
    return any(a and a.lower() in out_l and a.lower() not in base_l
               for a in _memory_anchors(card))


def _record_delivery(user_id, text: str, *, modality: str = "text", response=None) -> None:
    message_id = str(response.get("message_id") or "") if isinstance(response, dict) else ""
    reply_evidence.record_part(str(user_id), uuid4().hex, 0, text,
                               modality=modality, message_id=message_id)


async def _deliver_text(bot, user_id, text: str, image_paths, *, record: bool = True) -> None:
    from nonebot.adapters.onebot.v11 import Message, MessageSegment

    message = Message(text)
    for path in image_paths or ():
        message += MessageSegment.image(file=str(path))
    response = await bot.send_private_msg(user_id=user_id, message=message)
    if record:
        _record_delivery(user_id, message.extract_plain_text(), response=response)


async def _send_voice_images(bot, user_id, image_paths, *, log_suffix: str = "") -> None:
    """语音已送达，补发图片失败时不重发正文，也不另记一次回复。"""
    if not image_paths:
        return
    try:
        await _deliver_text(bot, user_id, "", image_paths, record=False)
    except Exception as e:
        print(f"⚠️ 主动语音配图发送失败（语音已发）{log_suffix}: {e}")


async def deliver_proactive(bot, user_id, text: str,
                            image_paths: list | None = None, *,
                            voice: bool = False) -> str:
    """把一条主动发言送到一个用户；返回 "voice" / "text" / "paused"。

    2026-10-23 用户定：触发主动发言时**直接走语音**，不再推动态/微博原文；
    配图随语音一起发。TTS 合成失败或内容含英文字母时发文字版
    （仍然不推原文）。所有异常由调用方按“单个好友失败不中断”处理。
    """
    from .voice import _tts_text, prepare_proactive_tts, send_voice

    if repeat_guard.paused(user_id):
        return "paused"
    if voice:
        prepared, why = prepare_proactive_tts(text)
        if prepared:
            try:
                ok = await send_voice(bot, str(user_id), True, prepared)
            except Exception as e:
                print(f"⚠️ 主动语音发送异常（改发文字）: {e}")
                ok = False
            if ok:
                _record_delivery(user_id, _tts_text(prepared), modality="voice")
                await _send_voice_images(bot, user_id, image_paths)
                return "voice"
            print("[主动] 语音合成/发送失败 → 改发文字版")
        else:
            print(f"[主动] 内容不适合语音（{why}）→ 改发文字版")

    await _deliver_text(bot, user_id, text, image_paths)
    return "text"


async def broadcast_proactive(bot, targets, text: str,
                              image_paths: list | None = None, *,
                              voice: bool = False, record: bool = True) -> dict:
    """把一条主动发言广播给多个用户：基线只合成一次，逐人记忆表达限并发。

    并发约束（2026-12-24 接入记忆表达）：
    - 记忆卡读取放到线程，不阻塞事件循环；
    - 逐人表达按唯一记忆卡去重，受 `PROACTIVE_MEMORY_CONCURRENCY`（默认 2：reply 池
      总并发 4、每模型 2，留一半槽位给聊天回复）和 `PROACTIVE_MEMORY_TIMEOUT`（默认 25s）
      约束，失败/超时回退共享基线文案；
    - TTS 始终**串行**合成（保护本地 GPT-SoVITS 与聊天语音），按唯一文案去重；
      无记忆的用户先用基线文案发走，个性化用户边合成边发送；
    - 发送并发仍由 `PROACTIVE_PUSH_CONCURRENCY`（默认 8）限制。
    没有 draft（降级/单测）时沿用确定性称呼替换。
    """
    from .voice import _tts_text, prepare_proactive_tts, send_voice_file, synthesize_voice

    ids = list(dict.fromkeys(str(t) for t in (targets or []) if t and not repeat_guard.paused(t)))
    if not ids:
        return {"voice": 0, "text": 0, "failed": 0, "total": 0}
    try:
        concurrency = max(1, int(os.environ.get("PROACTIVE_PUSH_CONCURRENCY", "8")))
    except ValueError:
        concurrency = 8
    try:
        memory_concurrency = max(1, int(get_flag("PROACTIVE_MEMORY_CONCURRENCY", "2")))
    except (TypeError, ValueError):
        memory_concurrency = 2
    try:
        memory_timeout = max(0.1, float(get_flag("PROACTIVE_MEMORY_TIMEOUT", "25")))
    except (TypeError, ValueError):
        memory_timeout = 25.0

    draft = getattr(text, "draft", None)
    if draft is not None and not memory_enabled():
        draft = None
    base_text = str(text)

    sem = asyncio.Semaphore(concurrency)
    stats = {"voice": 0, "text": 0, "failed": 0, "total": len(ids)}

    # 她发出去的是「正文 + 配图」：描述一次，拼到每个用户各自的记忆行里。
    image_prefix = ""
    if record and image_paths:
        desc = (await _describe_first_image(get_vision_client(), image_paths) or "").strip()
        desc = " ".join(desc.split())
        if len(desc) > 120:
            desc = desc[:120] + "…"
        head = f"发了{len(image_paths)}张图片"
        note = f"{head}：{desc}" if desc else head
        image_prefix = f"[{note}] "

    async def synth_for(msg: str) -> tuple[str | None, str]:
        prepared, why = prepare_proactive_tts(msg)
        if not prepared:
            print(f"[主动] 内容不适合语音（{why}）→ 这段改发文字")
            return None, ""
        wav = await synthesize_voice(prepared)
        if wav is None:
            print("[主动] 语音合成失败 → 这段改发文字")
            return None, ""
        return wav, _tts_text(prepared)

    async def deliver_one(uid: str, msg_text: str, wav_path: str | None, spoken: str) -> None:
        async with sem:
            if repeat_guard.paused(uid):  # 语音合成或排队期间可能刚触发暂停
                stats["total"] -= 1
                return
            try:
                voice_ok = False
                if wav_path:
                    try:
                        voice_ok = await send_voice_file(bot, uid, True, wav_path)
                    except Exception as e:
                        print(f"⚠️ 主动语音发送异常（改发文字）user={uid}: {e}")
                if voice_ok:
                    if record:
                        _record_delivery(uid, spoken, modality="voice")
                    await _send_voice_images(bot, uid, image_paths, log_suffix=f"user={uid}")
                    stats["voice"] += 1
                else:
                    await _deliver_text(bot, uid, msg_text, image_paths, record=record)
                    stats["text"] += 1
                if record:
                    append_bot_message(uid, (image_prefix + to_memory_line(msg_text)).strip())
            except Exception as e:
                stats["failed"] += 1
                print(f"⚠️ 主动推送失败 user={uid}: {e}")

    # ---- 无 draft：旧路径（确定性称呼替换；测试/降级用） ----
    if draft is None:
        names = await asyncio.to_thread(
            lambda: {uid: user_address_name(uid) for uid in ids})
        texts = {uid: personalize_message(base_text, names.get(uid, "")) for uid in ids}
        named = sum(1 for uid in ids if texts[uid] != base_text)
        wav_paths: dict[str, str] = {}
        spokens: dict[str, str] = {}
        if voice:
            for msg in dict.fromkeys(texts.values()):
                wav, spoken = await synth_for(msg)
                if wav:
                    wav_paths[msg], spokens[msg] = wav, spoken
        await asyncio.gather(*(
            deliver_one(uid, texts[uid], wav_paths.get(texts[uid]), spokens.get(texts[uid], ""))
            for uid in ids
        ))
        extra = f"，个性化 {named} 人/{len(set(texts.values()))} 种文案" if named else ""
        print(f"[主动] 广播 {stats['total']} 人：语音 {stats['voice']} / 文字 {stats['text']} / "
              f"失败 {stats['failed']}（并发 {concurrency}{extra}）")
        return stats

    # ---- 有 draft：高价值记忆卡逐卡表达 → 流水线语音合成 → 发送 ----
    cards = await asyncio.to_thread(lambda: {uid: user_state_card(uid) for uid in ids})
    plain_ids = [uid for uid in ids if not cards.get(uid)]
    card_ids = [uid for uid in ids if cards.get(uid)]
    eligible_ids = [uid for uid in card_ids if _card_eligible_for_memory(cards[uid])]
    skipped_ids = [uid for uid in card_ids if uid not in set(eligible_ids)]

    tasks: list[asyncio.Task] = []
    base_wav, base_spoken = (None, "")
    if voice:
        base_wav, base_spoken = await synth_for(base_text)
    # 无记忆卡 / 普通卡（只有地点、身份、相处等）直接用基线文案发走，
    # 不为它们调模型，也不多合成 TTS。
    for uid in plain_ids + skipped_ids:
        tasks.append(asyncio.create_task(deliver_one(uid, base_text, base_wav, base_spoken)))

    # 同一张高价值卡只调一次模型；同卡的多个用户共享同一句
    card_groups: dict[str, list[str]] = {}
    for uid in eligible_ids:
        card_groups.setdefault(cards[uid], []).append(uid)

    reply_client, _ = _generation_clients()
    llm_sem = asyncio.Semaphore(memory_concurrency)
    fallback_groups = 0
    rejected_groups = 0
    accepted_groups = 0
    base_messages = _expression_messages(draft, _expression_prompt(draft)) if card_groups else None

    # TTS 串行 worker + 文案去重：LLM 一产出就排队合成，不等所有卡都生成完
    tts_queue: asyncio.Queue = asyncio.Queue()
    tts_results: dict[str, asyncio.Future] = {}
    base_future = asyncio.get_running_loop().create_future()
    base_future.set_result((base_wav, base_spoken))
    tts_results[base_text] = base_future

    async def tts_worker() -> None:
        while True:
            msg = await tts_queue.get()
            try:
                if msg is None:
                    return
                fut = tts_results.get(msg)
                if fut is not None and fut.done():
                    continue
                try:
                    if msg == base_text and base_wav:
                        wav, spoken = base_wav, base_spoken
                    else:
                        wav, spoken = await synth_for(msg)
                except Exception as e:
                    print(f"⚠️ 主动记忆语音合成异常（改发文字）: {type(e).__name__}: {e}")
                    wav, spoken = None, ""
                if fut is not None and not fut.done():
                    fut.set_result((wav, spoken))
            finally:
                tts_queue.task_done()

    def tts_future(msg: str) -> asyncio.Future:
        fut = tts_results.get(msg)
        if fut is None:
            fut = asyncio.get_running_loop().create_future()
            tts_results[msg] = fut
            tts_queue.put_nowait(msg)
        return fut

    async def process_group(card: str, uids: list[str]) -> None:
        nonlocal fallback_groups, rejected_groups, accepted_groups
        async with llm_sem:
            try:
                out = await asyncio.wait_for(
                    _generate_expression(reply_client, draft, memory_card=card,
                                         base_messages=base_messages),
                    timeout=memory_timeout,
                )
            except Exception as e:
                print(f"⚠️ 主动记忆表达失败（回退共享文案）: {type(e).__name__}: {e}")
                out = None
        if not out:
            fallback_groups += 1
            msg = base_text
        elif not _meaningful_personalization(out, base_text, card):
            rejected_groups += 1
            msg = base_text
        else:
            accepted_groups += 1
            msg = out
        if voice:
            wav, spoken = await tts_future(msg)
        else:
            wav, spoken = None, ""
        for uid in uids:
            tasks.append(asyncio.create_task(deliver_one(uid, msg, wav, spoken)))

    worker = asyncio.create_task(tts_worker()) if (voice and card_groups) else None
    if card_groups:
        await asyncio.gather(*(process_group(card, uids) for card, uids in card_groups.items()))
    if worker is not None:
        tts_queue.put_nowait(None)
        await worker
    if tasks:
        await asyncio.gather(*tasks)
    extra = (f"，高价值卡 {len(card_groups)} 组/{len(eligible_ids)} 人"
             f"（采用 {accepted_groups}，无记忆锚点回退 {rejected_groups}，失败回退 {fallback_groups}）"
             f"，普通卡 {len(skipped_ids)} 人走基线")
    print(f"[主动] 广播 {stats['total']} 人：语音 {stats['voice']} / 文字 {stats['text']} / "
          f"失败 {stats['failed']}（并发 {concurrency}，记忆并发 {memory_concurrency}{extra}）")
    return stats


async def compose_proactive(content: str, source: str = "B站",
                            image_paths: list | None = None) -> str | None:
    """把一条动态/微博转成她会主动说的私聊消息；不适合主动说返回 None。

    2026-12-24 起拆两段：
      ① 理解层（粉丝视角摘录式要点，unclear 直接退回原文通知，不生成主动句）；
      ② 表达层（人设 + 要点 → 私聊一句）。
    返回带 `.draft` 的 `ProactiveText`（仍是 str），广播层据此给有记忆的好友逐人表达。
    素材走主链路：`gather_retrieval` + `build_message_list` 跟聊天共用同一份人格数据。
    失败（异常/空）也返回 None —— 由调用方决定退回通知模板还是不发。
    """
    text = (content or "").strip()
    if not proactive_enabled() or not text:
        return None
    set_llm_route("主动")   # 用量分账：这条链路的调用单独算一档（见 config._ROUTE）

    try:
        aux_client, zhipu_client = aux_clients_or(_get_clients)
        # 配图描述与"够不够"判断**并行**跑：两者互不依赖，串行等于白等多一次调用。
        # **有图就读**（2026-11-11 用户定）：正文和图是同一件事的两半，不能等她写
        # "⬇️/这个"才看图——很多动态正文只写一句，真正的看点全在配图里。
        desc_task = (asyncio.create_task(_describe_first_image(get_vision_client(), image_paths))
                     if image_paths else None)
        try:
            # 第一道闸：内容自己说不说得清。说不清 → 不发这一句（原文通知照发，信息不丢）。
            if not await content_is_clear(aux_client, text):
                return None
            image_desc = await desc_task if desc_task else ""
        finally:
            # 判官拦下时别把描述任务挂在那儿（它已经没用了）
            if desc_task and not desc_task.done():
                desc_task.cancel()
        image_block = ""
        if image_desc:
            image_block = (f"\n【这条的配图】{image_desc}"
                           f"\n（正文和配图是同一件事：正文说的 + 图里明确看得到的，一起组织这句话；"
                           f"她写「⬇️」「这个」「图片里那个」时，指的就是这张图）")
        # 素材：跟聊天同一个入口取。
        # `is_user_msg=False`——这条动态是**她自己发的**，不是"用户说的话"，
        # 所以跳过两个前提不成立的层（L3 行为、corpus 的"用户是不是在问她"判）。
        ctx = await gather_retrieval(text, text, "", aux_client, zhipu_client,
                                     is_user_msg=False)

        # 生成用主回复专用链（2026-11-14 用户定）：主动发言同样是用户可见的
        # 角色扮演输出，与主回复共用同一套模型/降级，不走辅助链的 agnes。
        reply_client, _ = _generation_clients()

        # 理解层只做结构化摘录，默认走免费 AUX 池（PROACTIVE_UNDERSTAND_AUX=0 回 REPLY）。
        understand_client, understand_model = _understanding_clients()
        parsed = await _understand_dynamic(understand_client, understand_model, text,
                                           image_block=image_block)
        # AUX 池偶发 JSON 不可解析或误标信息不足：这两种情况用 REPLY 复核一次，
        # 正常结果不额外花钱（宁可多一次调用，也不误杀或喂垃圾要点给表达层）。
        if (parsed is None or parsed.get("unclear")) and understanding_aux_enabled():
            print("[主动发言] 理解层 AUX 结果异常（无法解析或标信息不足）→ REPLY 复核一次")
            checked = await _understand_dynamic(reply_client, _generation_model(), text,
                                                image_block=image_block)
            if checked is not None:
                parsed = checked
        if parsed is None:
            parsed = _parse_understanding("", text)
        if parsed.get("unclear"):
            print("[主动发言] 理解层判为信息不足/看不清 → 不生成主动句（退回原文通知）")
            return None
        understanding = _format_understanding(parsed)

        draft = ProactiveDraft(
            content=text, source=source, understanding=understanding,
            image_block=image_block,
            fused_items=ctx["fused_items"],
            preference_items=ctx["preference_items"],
            core_stories=ctx["core_stories"],
        )
        out = await _generate_expression(reply_client, draft)
        if not out:
            return None
        return ProactiveText(out, draft)
    except Exception as e:
        print(f"⚠️ 主动发言生成失败（返回 None）: {e}")
        return None
