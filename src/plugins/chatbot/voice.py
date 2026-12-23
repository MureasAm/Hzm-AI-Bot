"""语音回复：GPT-SoVITS 合成 → QQ 语音消息（服务地址/参考音频/长度闸门见 constants.py 的
SOVITS_URL / SOVITS_REF_DIR / VOICE_MIN_LEN；总开关是 .env 的 VOICE_ENABLED）。

原则：成句(≥30字)回复朗读成语音条；短敷衍词、内心戏括号、英文字母走文字。
灰泽满实际回复多为 15~45 字一句（样本最长 60），语音覆盖"完整成句"档，朗读模型擅成句。
语音在回复路径里优先尝试，**超预算就放弃**（`_TTS_BUDGET_SEC`），失败自动回退文字分段
——绝不影响收到回复，也绝不让她卡在 TTS 上不说话。

合成结果的质量判据（`_is_acceptable`）：空洞（总长被撑爆）与截断（有效语音不够）都要拦。
不达标就换温度重合成；重试耗尽的取"最不烂"的一次发出去。缓存读回**照样复检**。
"""
import array
import asyncio
import hashlib
import math
import os
import re
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx

from nonebot.adapters.onebot.v11 import MessageSegment

from .constants import (
    SOVITS_URL, SOVITS_REF_DIR, VOICE_CACHE_DIR, VOICE_MIN_LEN, VOICE_MAX_LEN,
)
from .config import get_flag, get_voice_enabled

# 不可语音化的"内心戏/动作"括号（TTS 表达不了 → 这些回复走文字）
_INNER_VOICE_PARENS = ("小声", "心虚", "捂脸", "揉眼睛", "叹气", "皱眉", "低头", "脸红")
_LATIN_RE = re.compile(r"[A-Za-zＡ-Ｚａ-ｚ]")

# 短寒暄/高情绪词（晚安/早安/辛苦啦…）：命中可突破 VOICE_MIN_LEN 下限也朗读语音。
# 纯数据可随意增删——想让她"说出口"的短句就加这（如"晚安""好想你""记得想我"）。
# 只放宽长度闸门，内心戏括号/数字/链接这些内容铁则仍然最高优先（如"晚安（心虚）"仍文字）。
_GREETING_PHRASES = (
    # 问候
    "晚安", "早安", "早上好", "中午好", "下午好", "晚上好",
    "你好", "你好呀", "你好啊", "嗨", "欢迎",
    # 道别
    "拜拜", "再见", "明天见", "下次见", "先睡啦", "先去忙啦",
    # 高情绪应答/关切
    "辛苦啦", "谢谢你", "谢谢呀", "抱歉", "对不起",
    "在呀", "睡了吗", "还没睡", "到家了吗", "好久不见",
    "好想你", "想你啦", "记得想我", "想我了吗", "我也想你",
)

# 寒暄放宽只救"真·短应酬句"（≤12字）。别让 13~29 字的普通长句因为顺带提到
# "还没睡/你好/想你"这类词就突破下限被语音（那句就不是寒暄，是陈述）。
_GREETING_MAX_LEN = 12

_tts_lock = asyncio.Lock()   # 同时只合成一条（TTS 占 GPU，并发互相拖慢）


def _is_greeting(reply: str) -> bool:
    """是否命中短寒暄/高情绪词表（只判断词，长度由调用方管）。"""
    r = reply.strip(" 　～~。！!？?,，").lower()
    return any(g in r for g in _GREETING_PHRASES)


def should_voice(reply: str, min_len: int = VOICE_MIN_LEN,
                 max_len: int = VOICE_MAX_LEN, force: bool = False) -> bool:
    """判断这条回复是否适合朗读成语音条。

    长度/寒暄判断用**实际会读出来的文本**（_tts_text 剥括号后）——避免"原文带括号尾巴够 20 字、
    读出来只剩短句"的误触发。内心戏括号、数字、链接和英文字母按原文判断。
    语音 = 剥括号后成句(≥min_len) 或 短寒暄命中；短敷衍词("在呢")/含内心戏括号/链接仍打字。

    `force=True`：用户**点名要了语音**（消息里带"语音"，见 `voice_requested`）→
    放宽**长度**闸门，短句也读。内容铁则（内心戏括号/数字/链接）仍然最高优先，
    超长（>max_len）也仍走文字——这两类是"读出来就没意义/发不出去"，
    不是风格偏好（用户 2026-10-05 要的是"她肯开口"，不是"什么都念"）。
    """
    if not reply or _LATIN_RE.search(reply):
        return False
    # 内容铁则（看原文）：内心戏括号 TTS 表达不了 → 文字；数字/链接语音没法回看 → 文字
    if any(p in reply for p in _INNER_VOICE_PARENS):
        return False
    if re.search(r"\d{2,}|http|https|网址|邮箱", reply):
        return False
    # 长度看实际朗读文本：剥掉（笑）转换、其余括号剥除、去空白
    spoken = _tts_text(reply)
    if not spoken:
        return False
    n = len(spoken)
    if force and n <= max_len:
        return True
    in_range = min_len <= n <= max_len
    # 短寒暄命中 → 突破长度下限。只救"真·短应酬句"(≤_GREETING_MAX_LEN)，
    # 长句顺带提到词表词不算寒暄 → 按长度规则走文字。超长仍走文字分段
    greeting_ok = (not in_range) and n <= _GREETING_MAX_LEN and _is_greeting(spoken)
    return in_range or greeting_ok


# 用户**直接要语音**的说法（"能发语音吗""来条语音听听"）：命中 → 下一句回复直接朗读。
# 纯数据可随意增删；只放宽长度闸门，内容铁则（链接/数字/内心戏括号）不受它影响。
_VOICE_REQUEST_WORDS = ("语音", "录音", "发个声音")


def voice_requested(user_msg: str) -> bool:
    """用户这条消息是不是在**点名要语音**。

    为什么要它（用户 2026-10-05）：不少人发"能发语音吗"，而她的应答往往是
    "行啊""这就说给你听"这类**短句**——够不着 30 字下限、也不在寒暄表里，
    于是照样回文字，用户觉得"没听劝"。
    """
    return any(w in (user_msg or "") for w in _VOICE_REQUEST_WORDS)


_CN_DIGITS = "零一二三四五六七八九"
_CN_UNITS = ((100000000, "亿"), (10000, "万"), (1000, "千"), (100, "百"), (10, "十"))


def _cn_int(n: int) -> str:
    """整数 → 中文读法（0–亿级）。用于主动发言强制走语音时的数字预处理。"""
    if n < 0:
        return "负" + _cn_int(-n)
    if n < 10:
        return _CN_DIGITS[n]
    if n < 20:
        return "十" + (_CN_DIGITS[n - 10] if n > 10 else "")
    for unit, name in _CN_UNITS:
        if n >= unit:
            q, r = divmod(n, unit)
            s = _cn_int(q) + name
            if r == 0:
                return s
            if r < unit // 10:
                s += "零"
            return s + _cn_int(r)
    return str(n)


def _cn_number(raw: str) -> str:
    if "." in raw:
        whole, frac = raw.split(".", 1)
        return _cn_int(int(whole)) + "点" + "".join(_CN_DIGITS[int(d)] for d in frac)
    return _cn_int(int(raw))


def _cn_time(m) -> str:
    h, mi = int(m.group(1)), int(m.group(2))
    s = _cn_int(h) + "点"
    if mi == 0:
        return s
    if mi == 30:
        return s + "半"
    if mi < 10:
        return s + "零" + _CN_DIGITS[mi] + "分"
    return s + _cn_int(mi) + "分"


def numbers_to_chinese(text: str) -> str:
    """把阿拉伯数字转成 TTS 念得对的读法（时间/百分比/范围/小数/年份/整数）。

    只做"读法"，不动语义：18:00→十八点、3-5→三到五、50%→百分之五十、3.5→三点五、
    2026 年→二零二六年（年份逐位读）；7 位以上的长串也逐位读。
    """
    t = text
    t = re.sub(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)",
               lambda m: ("".join(_CN_DIGITS[int(d)] for d in m.group(1)) + "年"
                          + _cn_int(int(m.group(2))) + "月"
                          + _cn_int(int(m.group(3))) + "日"), t)
    t = re.sub(r"(?<!\d)(\d{1,2})月(\d{1,2})[日号]",
               lambda m: _cn_int(int(m.group(1))) + "月" + _cn_int(int(m.group(2))) + "日", t)
    t = re.sub(r"(?<!\d)(\d{1,2})[:：](\d{2})(?!\d)", _cn_time, t)
    t = re.sub(r"(?<!\d)-(\d+)(?!\d)", lambda m: "零下" + _cn_int(int(m.group(1))), t)
    t = re.sub(r"(\d+(?:\.\d+)?)%", lambda m: "百分之" + _cn_number(m.group(1)), t)
    t = re.sub(r"(?<!\d)(\d+)\s*[-~～—]\s*(\d+)(?!\d)",
               lambda m: _cn_int(int(m.group(1))) + "到" + _cn_int(int(m.group(2))), t)
    t = re.sub(r"(?<!\d)(\d+)\.(\d+)(?!\d)",
               lambda m: _cn_int(int(m.group(1))) + "点"
               + "".join(_CN_DIGITS[int(d)] for d in m.group(2)), t)
    t = re.sub(r"(?<!\d)((?:19|20)\d{2})(?!\d)",
               lambda m: "".join(_CN_DIGITS[int(d)] for d in m.group(1)), t)
    t = re.sub(r"(?<!\d)(\d{7,})(?!\d)",
               lambda m: "".join(_CN_DIGITS[int(d)] for d in m.group(1)), t)
    t = re.sub(r"(?<!\d)(\d+)(?!\d)", lambda m: _cn_int(int(m.group(1))), t)
    return t


def prepare_proactive_tts(text: str) -> tuple[str, str]:
    """主动发言强制走语音前的预处理；返回 (可读文本, 不能读的原因)。

    英文字母在清洗前判断，由调用方保留原文发送。可朗读的数字转成中文。
    """
    t = (text or "").strip()
    if not t:
        return "", "empty"
    if latin := _LATIN_RE.search(t):
        return "", f"latin:{latin.group()}"
    t = numbers_to_chinese(t)
    if re.search(r"\d", t):
        return "", "digit_left"
    cleaned = _tts_text(t)
    if not cleaned:
        return "", "empty_after_clean"
    return cleaned, ""


def _tts_text(reply: str) -> str:
    """清洗成"TTS 该念的那串字"：笑声明读、括号剥掉、符号过滤、破折号转停顿。

    顺带把自称 "hzm" 换成"灰泽满"：TTS 念不了这三个字母（会读成"诶吃贼诶姆"
    或干脆吞掉）。字数不变（都是三个字）。

    ⚠️ **符号过滤不是洁癖，是修 bug**（2026-10-12 实测）：GPT-SoVITS 对一批符号
    （`《》〈〉「」【】”‘` 和 ASCII 的 `( * # | ^ % $ @ < > · ; ±` 等）会**偶发吐出空音频**
    ——整条只剩 0.3~0.6 秒静音（whisper 转写："未检测到语音内容"）。而且**不稳定**：
    同一个符号换一次采样又正常了，所以没法逐个甄别、只能"只留该念的"。
    破折号是另一类：它**不塌，但被整个丢掉、不停顿**，前后字粘在一起
    （"你别——算了"念成"你别算了"，用户报的）→ 换成逗号给个自然停顿。
    """
    t = reply
    # 换自称要在别处之前做：括号里的 "（hzm心虚）" 反正会被剥掉，不影响
    t = re.sub(r"hzm", "灰泽满", t, flags=re.IGNORECASE)
    for pat, rep in (("（笑）", "哈哈哈"), ("（笑死）", "哈哈哈哈"),
                     ("（偷笑）", "嘿嘿嘿"), ("（尬笑）", "哈"), ("（苦笑）", "呵")):
        t = t.replace(pat, rep)
    # 破折号 → 逗号。TTS 会把它整个丢掉（不停顿），前后字粘起来听着很怪。
    t = re.sub(r"[—―─–]{1,}", "，", t)
    # 数字之间的连接号是"范围"（"3-5个"），丢掉会变成"35个"——改意思了，转成"到"。
    t = re.sub(r"(?<=\d)\s*[-‐](?=\d)", "到", t)
    # 括号**连内容一起**剥（内心戏/动作是文字专属表达，念出来没意义）。
    # ASCII 的 () 和全角的 （）【】[] 一视同仁。
    t = re.sub(r"[（(【\[][^）)】\]]*[）)】\]]", "", t)
    # 书名号/引号**只脱壳、留内容**："他看了《小王子》"→"他看了小王子"
    # （这些框住的是要念的内容，不能连内容一起丢）。
    t = re.sub(r"[《》〈〉「」『』“”‘’\"']", "", t)
    # 剩下 TTS 念不出来的（ASCII 符号/颜文字/emoji/书名号残渣）一律丢。
    t = re.sub(r"[^一-鿿A-Za-z0-9，。？！、：；…～~\s]", "", t)
    t = re.sub(r"\s+", " ", t)
    # 保留 API key 一类词间空格，避免英语前端收到粘成一串的单词。
    return re.sub(r"(?<![A-Za-z0-9]) | (?![A-Za-z0-9])", "", t)


# 参考音频：情绪档（可选，粗粒度；细粒度如"小声/心虚"做不到走文字）。
# 只放 ref_voice.wav（+同名 .txt 转写）就能跑——缺情绪档时自动回落默认/任一 .wav。
def _pick_tier(reply: str) -> str:
    if any(p in reply for p in ("笑", "哈哈", "！", "～")):
        return "ref_happy"
    if any(p in reply for p in ("困", "累", "唉", "……")):
        return "ref_lazy"
    return "ref_serious"


# 短句专用参考的阈值：期望时长低于它就用 ref_short。
# **为什么按长短分两条参考**（2026-10-30 实测，每条 40~66 次合成）：
#   · 现在这条 6.3 秒的参考（"居委会"那句）**长句很好**（坏率 0%、时长几乎正中），
#     但**短句坏率 ~35%**——大量只念半句/空壳；
#   · 训练集里那条 5.1 秒的（"萤火虫"）短句坏率 ~10%，长句也是 0% 坏、
#     只是节奏略慢（时长/期望 1.16 vs 0.96）。
#   所以不是"哪条更好"，是**长短各有一条更好**：短句走 ref_short，长句留 ref_voice。
_SHORT_REF_MAX_SEC = 4.0


def _ref_pool(reply: str) -> list:
    """这次合成可用的参考，**按优先级排好**。重试时依次轮换（2026-10-30）。

    为什么要一池子而不是一条：坏合成是"文本 × 参考"的交互——同一句话换条参考常常就正常了。
    固定一条重试，等于三种温度全压在同一条参考上，失败高度相关；
    轮换能把失败**解相关**：短句 6 次尝试最多用到 4 条不同的参考。

    顺序：短句 → ref_short 打头（实测短句坏率 ~10%，另一条长参考 ~35%）；
    长句 → 情绪档 / ref_voice 打头（长句 0% 坏率）。后面统一挂 alt 备用。
    """
    d = Path(SOVITS_REF_DIR)
    if not d.exists():
        return []
    expect = _expect_seconds(_tts_text(reply or ""))
    order = []
    if 0 < expect < _SHORT_REF_MAX_SEC:
        # 短句：ref_short 打头，最后仍要落回情绪档/ref_voice——缺 ref_short 时不能没得用
        order += ["ref_short", "ref_alt1", "ref_alt2", "ref_alt3",
                  _pick_tier(reply or ""), "ref_voice"]
    else:
        # 长句仍先试情绪档/默认参考；ref_short 放第二顺位：
        # 2026-11-01 线上 ref_voice/ref_alt* 在服务端偶发“音频加载失败”，
        # 长句池原本没有 ref_short，导致 proactive 重试 3 次全落在坏参考上。
        order += [_pick_tier(reply or ""), "ref_voice", "ref_short", "ref_alt1", "ref_alt2"]
    out = []
    for name in order:
        p = d / f"{name}.wav"
        if p.exists() and p not in out:
            out.append(p)
    if not out:
        out = sorted(d.glob("*.wav"))[:1]
    return out


def _resolve_ref(reply: str) -> Path | None:
    """首选参考（缓存键/日志用）；完整可轮换的池子见 `_ref_pool`。"""
    pool = _ref_pool(reply)
    return pool[0] if pool else None


def _read_prompt_text(ref_path: Path) -> str:
    """读参考音频同名 .txt 的转写（灰泽满在这段里说的话），GPT-SoVITS 靠它对齐。
    缺失则空串（仍能合成但对齐/音质弱）——放音频时建议带一份同名 .txt。"""
    txt = ref_path.with_suffix(".txt")
    if txt.exists():
        return txt.read_text(encoding="utf-8").strip()
    return ""


# ── 静音 / 有效语音判定 ────────────────────────────────────────────────
# 判决线**必须相对本文件峰值取**，不能写死（2026-10-11 拿 3438 个缓存文件实测）：
# 线上 wav 是 32kHz，底噪常在 RMS 300~500 —— 旧代码写死 _SILENCE_RMS = 300，
# 恰好骑在底噪上，于是"整条只剩底噪"的坏条子被判成"满是人声"：60 秒的条子里
# 只有 2 秒人声，裁静音**一个字都没裁掉**（空操作）。正常语音窗 RMS 在数千，
# 取峰值的 5%（下限 800）能把语音和底噪干净分开。
_ACTIVE_RMS_FLOOR = 800.0    # 绝对下限（整体音量都很小时，别把判决线压进底噪里）
_ACTIVE_RMS_REL = 0.05       # 相对本文件峰值
_SILENCE_WIN_SEC = 0.05      # 能量统计窗秒数
_SILENCE_MARGIN_SEC = 0.05   # 裁完留的边距，防咬掉字头字尾
_QUIET_TAIL_SEC = 0.2        # 保留紧接人声的轻尾音，最多再留 200 ms
# 句中"空"超过 _GAP_SEC 就是合成故障（不是她停顿），压到 _GAP_KEEP_SEC。
# 正常换气不到 1 秒、省略号停顿也就 1 秒出头，3 秒以上只有坏合成才会出现。
_GAP_SEC = 3.0
_GAP_KEEP_SEC = 0.6


def _read_mono_wav(wav_path: Path) -> tuple[array.array, int] | tuple[None, int]:
    """读 16-bit 单声道 wav → (样本数组, 采样率)。格式不符 / 读不动 → (None, 0)。"""
    try:
        with wave.open(str(wav_path), "rb") as w:
            if w.getsampwidth() != 2 or w.getnchannels() != 1:
                return None, 0
            rate = w.getframerate()
            a = array.array("h")
            a.frombytes(w.readframes(w.getnframes()))
        return a, rate
    except Exception:
        return None, 0


def _rms(seg: array.array) -> float:
    return math.sqrt(sum(x * x for x in seg) / len(seg)) if len(seg) else 0.0


def _windows(a: array.array, rate: int) -> list[tuple[int, int]]:
    """样本区间列表，每窗 _SILENCE_WIN_SEC（最后一窗可能不足）。"""
    hop = max(1, int(rate * _SILENCE_WIN_SEC))
    return [(s, min(s + hop, len(a))) for s in range(0, len(a), hop)]


def _active_threshold(vals: list[float]) -> float:
    """判决线：本文件峰值的 _ACTIVE_RMS_REL，但不低于 _ACTIVE_RMS_FLOOR。"""
    peak = max(vals) if vals else 0.0
    return max(_ACTIVE_RMS_FLOOR, peak * _ACTIVE_RMS_REL)


def _speech_seconds(wav_path: Path) -> float:
    """wav 里有效语音(能量超判决线)的秒数——量的是她**真的说了多久**。读不动 → 0.0。"""
    a, rate = _read_mono_wav(wav_path)
    if a is None or not len(a):
        return 0.0
    vals = [_rms(a[lo:hi]) for lo, hi in _windows(a, rate)]
    thr = _active_threshold(vals)
    return sum(1 for v in vals if v > thr) * _SILENCE_WIN_SEC


def _wav_duration(wav_path: Path) -> float:
    """wav 总时长（秒）。"""
    try:
        with wave.open(str(wav_path), "rb") as w:
            return w.getnframes() / w.getframerate()
    except Exception:
        return 0.0


def _clean_wav(wav_path: Path, *, check_opening_interjection: bool = False) -> tuple[float, float]:
    """就地清理刚合成的 wav，并回报质量：**裁掉首尾静音 + 压掉句中超长空洞**。

    返回 (有效语音秒数, 不含额外尾音保护区的时长)。额外边距不计入完整度判定。
    格式不符 / 整段无声 → 原样不动（宁可发原件，
    也不能把语音裁没）；解析失败返回 (0.0, 原总长)。
    V5 的「诶，」开头会缩短第一处过长空白。单独的片头拖音返回 (0.0, 0.0) 触发重试。

    坏合成有两种形态，这里一起治：
    - "说两句 + 十几秒空尾"（首尾裁剪治它）；
    - "说两句 + 中间几十秒空"（首尾裁剪完全治不了，要切句中）。
    """
    try:
        a, rate = _read_mono_wav(wav_path)
        if a is None or not len(a):
            return 0.0, 0.0
        wins = _windows(a, rate)
        vals = [_rms(a[lo:hi]) for lo, hi in wins]
        threshold = _active_threshold(vals)
        loud = [v > threshold for v in vals]
        if not any(loud):
            return 0.0, len(a) / rate      # 整段无声：不裁
        first = loud.index(True)
        last = len(loud) - 1 - loud[::-1].index(True)
        margin = int(rate * _SILENCE_MARGIN_SEC)
        # 保留区间：先取 [首个有声窗-边距, 末个有声窗+边距]，再把句中超长空洞切成两半
        cur = max(0, wins[first][0] - margin)
        keeps: list[tuple[int, int]] = []
        i = first
        while i <= last:
            if loud[i]:
                i += 1
                continue
            j = i
            while j <= last and not loud[j]:
                j += 1
            gap_lo, gap_hi = wins[i][0], wins[j - 1][1]
            gap_sec = (gap_hi - gap_lo) / rate
            cut_gap = gap_sec >= _GAP_SEC
            keep_sec = _GAP_KEEP_SEC
            if check_opening_interjection and gap_sec >= 0.25:
                check_opening_interjection = False
                opening_sec = (gap_lo - wins[first][0]) / rate
                # 只看开头短有声段后的第一个停顿。已有样本的拖音段约 1.25 秒，后接 1.3 秒空白。
                if 0.9 <= opening_sec <= 2.0 and gap_sec >= 0.50:
                    return 0.0, 0.0
                if opening_sec <= 0.70 and gap_sec >= 0.65:
                    cut_gap, keep_sec = True, 0.30
            half = int(rate * keep_sec / 2)
            if cut_gap and gap_lo + half < gap_hi - half:
                keeps.append((cur, gap_lo + half))
                cur = gap_hi - half
            i = j
        active_end = wins[last][1]
        tail_end = active_end
        tail_windows = int(_QUIET_TAIL_SEC / _SILENCE_WIN_SEC)
        for idx in range(last + 1, min(len(wins), last + 1 + tail_windows)):
            if vals[idx] == 0:
                break
            tail_end = wins[idx][1]
        end = min(len(a), tail_end + margin)
        extra_tail = end - min(len(a), active_end + margin)
        keeps.append((cur, end))
        cleaned = array.array("h")
        for lo, hi in keeps:
            cleaned += a[lo:hi]
        # 临时文件 + 原子替换：写的正是缓存文件本身，写坏一半会让缓存里躺着个坏 wav
        tmp = Path(f"{wav_path}.tmp")
        with wave.open(str(tmp), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(cleaned.tobytes())
        os.replace(tmp, wav_path)
        return sum(loud) * _SILENCE_WIN_SEC, (len(cleaned) - extra_tail) / rate
    except Exception:
        return 0.0, _wav_duration(wav_path)   # 裁不动就发原件，别把语音裁没了


# 期望时长口径（2026-10-11 标定：2340 条真实缓存回归 + 4 条纯英文实跑）。
# 旧的单一 4.2 字/秒把中文估长了 40%（真实语速中位 5.75 字/秒），于是判定线恰好压在
# 正常分布的 p25 上——"说得稍快"的正常条子会被误判成截断。
#
# 拉丁串要分两种，别用一个数：
# - 夹在中文里的（"P5R""VirtuaReal""QQ"）多是被**逐字母念**出来的，慢 → 回归得 10.5 字符/秒；
# - 整句英文走英语前端，连读，实测 16~19 字符/秒（旧口径按中文字速估，能把期望撑到 3 倍，
#   于是每条英文回复都被判"截断"、白白重合成三次）。
# ⚠️ 2026-10-30 重新标定：5.9 是照"直播语速"估的，**合成出来实际只有 ~4 字/秒**
# （实测：54 字 → 14.0s；32 字 → 7.0~8.9s）。估太快会让"期望时长"偏短：
#   · 正常音频被当成"撑爆"反复重试（日志里那些"疑似截断或空洞，重试"多半是冤枉的）；
#   · 真被截断的反而轻松过 0.6 门槛 → **尾音丢了也照样发出去**（用户报的"丢尾音"）。
_CJK_PER_SEC = 4.0
_LATIN_PER_SEC = 10.5
_ENGLISH_PER_SEC = 16.0
_MIN_SPEECH_RATIO = 0.6   # 有效语音 ≥ 期望的 60% 才算"读完整"
# 总长上限相对期望的倍数。2026-10-30 从 1.6 提到 2.5：语速标定改准（4.0 字/秒）之后，
# 真实成品里 1.6x 会误伤 2.1%（"说得慢"不是坏），2.5x 只剩 0.7% 的**真跑飞**（60 秒那类），
# 这种宁可改发文字。
_MAX_TOTAL_RATIO = 2.5
_MIN_TOTAL_SEC = 5.0      # 短句只查"总长不超过这个绝对上限"，不按比例（期望太小没意义）
_CHECK_MIN_CHARS = 8      # 短于这么多字不查"读完整"（"晚安"本来就短）

_CJK_RE = re.compile(r"[一-鿿]")

# ── 停顿：分段合成 + 片段间隔（2026-12-10）────────────────────────────
# 用户报"停顿太少了"。逐项量过（3 条真实回复 ×5 组参数 ×2 种子 + 4 条文本 ×5 次，
# 指标是 20ms 能量窗按 voice.py 判决线切的 ≥150ms 静音段）：
#   · **采样参数不是停顿的旋钮**：top_k/top_p/temperature 由 5/0.85/0.8 放到 15/1.0/1.0，
#     停顿数 2→1、完整度 0.76→0.71（更容易念得快/漏半句），没有换来更多停顿；
#   · **speed_factor 只拉长时间**：0.85 让整条长 15%，停顿占比 0.089→0.105，停顿数不变；
#   · **改文本标点也没用**：「，」→「。」后停顿数 1~3→1~3、有效语音反而变短（8.9→8.44s）；
#     追加「，……」后**与原文逐项相同**——上游 replace_consecutive_punctuation/clean_text
#     把它们并掉/丢掉了，喂不进去；
#   · **cut0 下 fragment_interval 根本不生效**（整句只有一个片段，没有片段间隔可插）。
# 唯一确定性入口是分段：cut5 后线上 588 条可反查原文的成品里，停顿中位 1 个→3~4 个、
# 停顿占比 9%→17~22%、每 10 秒停顿 1.8→5.1（她自己的参考音频是 3.6~8.8/10s），
# 而**有效语音秒数不变**（复验过没有 2026-09 那种"cut5 吞句"：语音秒数与 cut0 持平，
# 20 次复合成里 1 次撞"截断"门、cut0 是 0 次，重试能兜住）。
# 代价：每次合成多 ~2 秒（6.3s→8.5s，仍在 _TTS_BUDGET_SEC 内）；每个片段都从参考音频
# 的句首语气起步，所以语调会按分句重置。
# ⚠️ 上游 TextPreprocessor 有 merge_short_text_in_array(...,5)：**不足 5 字的片段会并回
# 相邻片段**。所以「晚安啦，今天也辛苦啦，早点睡。」这种短句仍是一个片段（拿不到停顿）；
# 30 字以上的回复 99.9% 会被切成 ≥2 段（平均 3.7 段）。
# 改这两个值要同时改下面的缓存子目录名（停顿/总长变了，旧音频不再等价）。
_SPLIT_METHOD = "cut5"
_FRAGMENT_INTERVAL = 0.3
_CACHE_LAYOUT = "tail-v3"

# 重试：同一句话换温度重合成。GPT-SoVITS 偶发截断/空洞，换温度能救回一部分。
_TTS_TEMPERATURES = (0.8, 0.95, 0.85)
_TTS_ATTEMPT_TIMEOUT_SEC = 30.0   # 单次 HTTP 上限（旧值 120s，卡住时把"她一个字都不发"拖到 6 分钟）
_TTS_MIN_ATTEMPT_SEC = 6.0        # 剩余预算不够再来一次就别试了
_TTS_BUDGET_SEC = 45.0            # 一次语音从开始到必须出结果的总预算（含等锁），超了走文字


def _expect_seconds(text: str) -> float:
    """估这条文本读出来该有多长（秒）。标点不计（标定里被常数项吸收了）。"""
    cjk = len(_CJK_RE.findall(text))
    latin = len(_LATIN_RE.findall(text))
    if not cjk:
        return latin / _ENGLISH_PER_SEC
    return cjk / _CJK_PER_SEC + latin / _LATIN_PER_SEC


def _bloat_limit(expect: float) -> float:
    """总长的上限：超过它 = 被空洞撑爆了。"""
    return max(expect * _MAX_TOTAL_RATIO, _MIN_TOTAL_SEC)


# 峰值低于它 = **有长度但没声音**（16bit 满量程 32767）。
# 实测（2026-10-30）：正常合成峰值 16000~32000；那批"语音条无声"的只有 300~650，
# 时长也短（0.34~0.5s）——**不是 FP16 的问题**（显卡是 4060，而且同一句反复合成
# 会时好时坏，纯文本相关）。检测得到就直接不发，退回文字。
_SILENT_PEAK = 1000

# 总长不到期望的这个比例 = **模型只念了半句就停**，这种"有声音但听不懂"比不发更糟。
# 真实案例（2026-10-30 主动发言）：「快递到了，可爱捏。」7 个汉字，期望 1.75s，
# 合成出来 1.05s、峰值很正常（31632）——**不是静音，是只念了"快点"两个字**，
# whisper 转写只剩"快点"。原来这种会被判"不达标"，但仍按"发最不烂的一次"发出去。
_MIN_TOTAL_RATIO = 0.7


def _peak_amplitude(wav_path: Path) -> int:
    """16bit PCM 的峰值幅度；读不了返回 -1（不该因为读失败就判定静音）。"""
    try:
        with wave.open(str(wav_path), "rb") as w:
            if w.getsampwidth() != 2:
                return -1
            raw = w.readframes(w.getnframes())
        if not raw:
            return 0
        a = array.array("h")
        a.frombytes(raw)
        return max(max(a), -min(a))
    except Exception:
        return -1


def _too_short(total: float, expect: float) -> bool:
    """总长不到期望的 70% = 只念了半句（"有声音但听不懂"）。"""
    return expect > 0 and total < expect * _MIN_TOTAL_RATIO


def _has_plausible_duration(total: float, expect: float) -> bool:
    return 0 < total <= _bloat_limit(expect) and not _too_short(total, expect)


def _is_acceptable(sec: float, total: float, expect: float, n_chars: int) -> bool:
    """这条合成结果能不能用：**没被撑爆（空洞）且没被砍掉半句（截断）**。"""
    if not _has_plausible_duration(total, expect):
        return False
    return n_chars < _CHECK_MIN_CHARS or sec >= expect * _MIN_SPEECH_RATIO


def _quality_score(sec: float, total: float, expect: float) -> float:
    """都不达标时"谁更不烂"：先比有效语音长短，被空洞撑爆的按撑爆比例打折。"""
    limit = _bloat_limit(expect)
    return sec if total <= limit else sec * (limit / total)


def _tts_payload(text: str, ref_path: Path, prompt_text: str, temperature: float,
                 *, use_turbo: bool) -> dict:
    """组装单次合成请求。V2 不接收 Turbo 的专属参数。"""
    payload = {
        "text": text, "text_lang": "zh",
        "ref_audio_path": str(ref_path),
        "prompt_text": prompt_text, "prompt_lang": "zh",
        "top_k": 5, "top_p": 0.85, "temperature": temperature,
        "speed_factor": 1.0, "media_type": "wav",
        "text_split_method": _SPLIT_METHOD,
        "fragment_interval": _FRAGMENT_INTERVAL,
    }
    if use_turbo:
        payload.update(sample_steps=4, cfg_rate=0.0, use_cuda_graph=False, use_flash_attention=False)
    return payload


async def _synthesize(reply_text: str, deadline: float | None = None) -> str | None:
    """GPT-SoVITS 合成 → wav 路径（带缓存）。未启用 / 失败 / 超预算返回 None。

    `deadline`：整个语音通道的截止时刻（`loop.time()` 口径，调用方在**进锁之前**算好）。
    卡住时"她一个字都不发"是最糟的结果——所以预算到点就放弃语音，让调用方回退文字。
    """
    if not get_voice_enabled():
        return None
    text = _tts_text(reply_text)
    if not text:
        return None
    # 短句参考用独立前缀。旧 WAV 已裁掉的轻尾音无法恢复，新目录按需重合成。
    pool = _ref_pool(reply_text)
    ref_path = pool[0] if pool else None
    stem = "voice_short" if ref_path is not None and ref_path.stem == "ref_short" else "voice"
    use_turbo = get_flag("SOVITS_PROFILE", "v5-turbo") != "v2"
    # 用原文区分普通逗号和有意加长的破折号、问号或省略号。
    check_opening_interjection = use_turbo and bool(re.match(r"^\s*[诶欸][，,]\s*[一-鿿]", reply_text))
    cache_key = f"opening-interjection\0{text}" if check_opening_interjection else text
    h = hashlib.md5(cache_key.encode("utf-8")).hexdigest()
    # e10 单独保存，避免回放旧 GPT 在同一台词上生成的音频。
    cache_dir = VOICE_CACHE_DIR / "v5-turbo" / "s1v3-e10" if use_turbo else VOICE_CACHE_DIR
    cached = cache_dir / _CACHE_LAYOUT / f"{stem}_{h}.wav"
    expect = _expect_seconds(text)
    if cached.exists():
        # 缓存读回**必须复检**：不然历史坏条子（空洞/截断，3400+ 个文件里的那些）
        # 会被永久复用。复检顺手清一遍（幂等），不合格就重合成、覆盖它。
        sec, total = _clean_wav(cached, check_opening_interjection=check_opening_interjection)
        if (_is_acceptable(sec, total, expect, len(text))
                and _peak_amplitude(cached) >= _SILENT_PEAK):
            return str(cached)
        print(f"[语音] 缓存不合格（{cached.name}）：有效{sec:.1f}s/判定{total:.1f}s vs "
              f"期望{expect:.1f}s，重新合成")
    if ref_path is None:
        print(f"⚠️ 参考音频缺失: {SOVITS_REF_DIR} 下没有 .wav（放 ref_voice.wav 即可起步）")
        return None
    # Turbo 会给不足四字的起始分句补前置句号。原读法失败后，保留语气词并和下文连读。
    retry_text = re.sub(r"^([嗯恩诶欸呃唔哦啊]{1,3})[？！]+(?=[一-鿿])", r"\1", text) if use_turbo else text
    loop = asyncio.get_running_loop()
    best: tuple[float, bytes, float, float] | None = None   # (质量分, 字节, 有效秒, 总秒)
    # 短句多试几次（2026-10-30 实测）：模型对短句是**双峰**的——同一个文本反复合成，
    # 要么正常（1.4~3s），要么直接给个 0.34s/峰值 600 的空壳，或者只念半句就停。
    # 单次坏率约 1/3，3 次全坏 ≈ 3.7%；短句每次编译只要 1~2s，试到 6 次能把全坏压到 0.4%。
    temps = _TTS_TEMPERATURES * (2 if expect < 3.0 else 1)
    for attempt, temperature in enumerate(temps):
        left = None if deadline is None else deadline - loop.time()
        if left is not None and left < _TTS_MIN_ATTEMPT_SEC:
            # 预算不够：第一次就别开口，重试则不再试（等锁也可能把预算耗光）
            print(f"[语音] {'预算不足，跳过合成' if not attempt else '预算用完，不再重试'}"
                  f"（剩 {left:.0f}s）")
            break
        timeout = (_TTS_ATTEMPT_TIMEOUT_SEC if left is None
                   else max(3.0, min(_TTS_ATTEMPT_TIMEOUT_SEC, left)))
        # 每次重试用**不同的参考**（轮换）：坏合成多半是某条参考对这句话不合适。
        cur_ref = pool[attempt % len(pool)]
        prompt_text = _read_prompt_text(cur_ref)
        try:
            payload = _tts_payload(retry_text if attempt else text, cur_ref, prompt_text,
                                   temperature, use_turbo=use_turbo)
            # 本地 TTS 直连，避免系统代理断开连接。
            async with httpx.AsyncClient(timeout=timeout, trust_env=False) as client:
                resp = await client.post(SOVITS_URL, json=payload)
            if resp.status_code == 200 and resp.content:
                cached.parent.mkdir(parents=True, exist_ok=True)
                with TemporaryDirectory(dir=cached.parent) as scratch:
                    candidate = Path(scratch) / "candidate.wav"
                    candidate.write_bytes(resp.content)
                    sec, total = _clean_wav(candidate, check_opening_interjection=check_opening_interjection)
                    peak = _peak_amplitude(candidate)
                    if peak >= _SILENT_PEAK and _is_acceptable(sec, total, expect, len(text)):
                        os.replace(candidate, cached)
                        return str(cached)
                    if peak >= _SILENT_PEAK and _has_plausible_duration(total, expect):
                        score = _quality_score(sec, total, expect)
                        if best is None or score > best[0]:
                            best = (score, candidate.read_bytes(), sec, total)
                if peak >= 0 and peak < _SILENT_PEAK:
                    print(f"[语音] 第{attempt+1}次 静音（峰值{peak}，有效{sec:.2f}s），重试")
                    continue
                print(f"[语音] 第{attempt+1}次 有效{sec:.1f}s/判定{total:.1f}s vs 期望{expect:.1f}s，"
                      f"疑似截断或空洞，重试")
            else:
                print(f"⚠️ TTS 合成非200: {resp.status_code}")
        except Exception as e:
            print(f"⚠️ TTS 合成失败(第{attempt+1}次): {e}")
    if best is None:
        return None
    _, best_bytes, best_sec, best_total = best
    print(f"⚠️ 多次合成仍不达标（有效{best_sec:.1f}s/判定{best_total:.1f}s vs 期望{expect:.1f}s），"
          f"使用有效语音最长的一次")
    with TemporaryDirectory(dir=cached.parent) as scratch:
        candidate = Path(scratch) / "candidate.wav"
        candidate.write_bytes(best_bytes)
        os.replace(candidate, cached)
    return str(cached)


def _to_qq_voice(wav_path: str) -> str | None:
    """本地音频 → NapCat 能读取并转为 QQ 语音的 file URI。

    ⚠️ **必须是正斜杠**。`Path.resolve()` 在 Windows 上给出反斜杠路径，直接拼进
    `file:///` 会得到 `file:///D:\\a\\b.wav`——这**不是合法的 file URL**：
    NapCat 是 Node 写的，URL 解析会把反斜杠当成路径里的普通字符（不是分隔符），
    于是去找一个叫 `D:\a\b.wav` 的文件，找不到 → 语音发不出去。
    踩坑：接入方案「三.4」当初试通的是 `file:///D:/...`（正斜杠），实现时用了
    `.resolve()` 忘了转 `.as_posix()`，于是一直在发反斜杠版本。

    `as_uri()` 使用正斜杠，并编码曲名中的 `%`、`#`、空格等字符。
    NapCat 读取本地 file URI 时会解码一次，曲名里的字面 `%20` 因此保留为 `%20`。
    """
    if not wav_path:
        return None
    return Path(wav_path).resolve().as_uri()


async def synthesize_voice(reply_text: str, deadline: float | None = None) -> str | None:
    """合成一条语音，返回 wav 路径；未启用/失败/超预算返回 None。

    和 `send_voice` 拆开是为了**广播主动发言时只合成一次**：同一句话发给 300 个好友，
    没必要每个好友都进一次 TTS 锁、复检一次缓存。
    """
    if _LATIN_RE.search(reply_text):
        return None
    loop = asyncio.get_running_loop()
    deadline = deadline or (loop.time() + _TTS_BUDGET_SEC)
    async with _tts_lock:
        left = deadline - loop.time()
        if left <= 0:
            print(f"[语音] 预算已被前一条合成占满（{_TTS_BUDGET_SEC:.0f}s），走文字")
            return None
        try:
            # 外层 wait_for 是**兜底**：就算 httpx 的超时没生效（或 _synthesize
            # 哪天被改坏），这一层也保证到点返回，不会一直挂着她不说话。
            return await asyncio.wait_for(_synthesize(reply_text, deadline=deadline), left)
        except asyncio.TimeoutError:
            print(f"⚠️ 语音合成超预算（{_TTS_BUDGET_SEC:.0f}s），改走文字")
            return None


async def send_voice_file(bot, target_id: str, is_private: bool, wav_path: str) -> bool:
    """把已经合成好的 wav 作为语音消息发给一个人；失败返回 False（不吞异常细节）。"""
    voice_file = _to_qq_voice(wav_path)
    if not voice_file:
        return False
    if is_private:
        await bot.send_private_msg(user_id=target_id,
                                   message=MessageSegment.record(file=voice_file))
    else:
        await bot.send_group_msg(group_id=target_id,
                                 message=MessageSegment.record(file=voice_file))
    return True


async def send_voice(bot, target_id: str, is_private: bool, reply_text: str) -> bool:
    """朗读语音：合成 → 转 QQ 语音 → 发送。

    返回是否发送成功。成功 True（调用方不再发文字）；未启用/合成失败/**超预算**返回 False，
    由调用方回退文字分段——语音是优先通道不是唯一通道，绝不影响收到回复。

    预算是硬约束（2026-10-11 加）：卡住的 TTS 曾经能让她 **6 分钟一个字都不发**
    （timeout 120s × 最多 3 次重试，而文字兜底排在语音后面）。deadline 在**进锁之前**
    算好，所以"排队等锁"也算在预算里；到点就放弃语音、交给文字兜底。
    """
    voice_file = None
    try:
        wav_path = await synthesize_voice(reply_text)
        if not wav_path:
            return False
        voice_file = _to_qq_voice(wav_path)
        if not voice_file:
            return False
        if not await send_voice_file(bot, target_id, is_private, wav_path):
            return False
        print(f"[语音] 已发送语音 {len(_tts_text(reply_text))}字 file={voice_file}")
        return True
    except Exception as e:
        # 把 file= 一起打出来：语音发不出去时，第一个要确认的就是"发出去的到底是什么路径"
        # （曾经发的是反斜杠版 file:///D:\...，非法 URL，见 _to_qq_voice 的注释）
        print(f"⚠️ 语音发送失败（忽略，文字已回）: {e}")
        print(f"    发出去的 file={voice_file!r}")
        return False
