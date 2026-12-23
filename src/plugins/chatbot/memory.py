"""短期记忆读写，带进程内文件锁。**一个会话一个文件**（`user_memory/short_term/<id>.json`）。

为什么按会话拆文件（2026-10-08）：
- 原来全挤在 `short_term.json` 一个文件里 —— 每条消息都要**把全部会话读出来、整份写回去**，
  写放大随用户数线性增长（实测已经 175 会话 / 223KB，还在涨）。
- 单文件也不方便人工查看：谁的对话都糊在一起。
- 拆开之后：一次读写只碰一个会话（O(1)）；**删某人的历史 = 删一个文件**。
- 旧单文件首次运行会自动拆分，原件改名为 `.json.migrated` 留下（不删数据）。

NoneBot 单进程运行，同一时刻可能有多条消息触发写入，
用 threading.Lock 保证「读-改-写」原子化，防止并发互相覆盖。

**长期记忆已于 2026-10-12 换血**：v1 的 `memory_manager.py`（自由文本卡）整个删除，
长期记忆全部由 `memory_v2` 承担。这里只保留短期记忆 + `humanize_gap`（时长措辞，
从 v1 搬来——它被 core/session_memory 共用）。
"""
import datetime
import json
import os
import re
import threading
import time
from pathlib import Path

from .constants import PROJECT_ROOT, MEMORY_FILE, MEMORY_DIR, SHORT_MEMORY_LINES


def humanize_gap(seconds: float) -> str:
    """把"过了多少秒"说成人话（"3天"/"2小时"）。<90 秒返回空串——同一场对话里不必提。

    只做粗粒度近似：她要的是"知道过了多久"这个概念，不是精确时长。
    （2026-10-12 从 v1 的 `memory_manager.py` 搬来，随 v1 清理。）
    """
    try:
        seconds = float(seconds)
    except (TypeError, ValueError):
        return ""
    if seconds < 90:
        return ""
    if seconds < 3600:
        return f"{int(seconds // 60)}分钟"
    if seconds < 86400:
        return f"{int(seconds // 3600)}小时"
    days = int(seconds // 86400)
    if days < 30:
        return f"{days}天"
    months = days // 30
    return f"{months}个月"

# 短期记忆文件锁（进程内）
_memory_lock = threading.Lock()

_migrated = False


def _file_for(user_id: str) -> Path:
    """某个会话的历史文件。id 只可能是 QQ 号/群号，仍然过滤一遍防路径穿越。"""
    name = re.sub(r"[^\w.-]", "_", str(user_id))
    return MEMORY_DIR / f"{name}.json"


def _read_json(path: Path):
    """读一个 JSON 文件；缺失/空/坏 → None（调用方决定怎么兜底）。"""
    if not path.exists():
        return None
    try:
        content = path.read_text(encoding="utf-8").strip()
        return json.loads(content) if content else None
    except (json.JSONDecodeError, OSError):
        return None


def _write_json(path: Path, data) -> None:
    """写 JSON 文件（先写 .tmp 再 replace：避免写一半被读到半个文件）。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def archive_legacy_file(path: Path) -> Path:
    """把"拆完的旧单文件"改名留档，返回归档路径。

    ⚠️ **目标已存在时要换个名字，绝不能直接 rename**（2026-10-14 修）：
    `Path.rename` 在 Windows 上目标存在会抛 `FileExistsError`，而"归档已经在了"恰恰是
    **第二次及以后每次启动**的常态（第一次拆完就产生了 `.migrated`）。
    于是 `.rename()` 每次抛、只打一句警告、**永远退回读旧单文件**——
    `session.json` 的迁移从 2026-10-09 起就一直是这样失败的（每次启动刷一句警告）。
    现在：目标占了就加时间戳另存，照样留档、不覆盖旧档、不丢数据。

    `chatlog.py` / `session_memory.py` 的同类迁移都调它（同一份实现，别再各写一遍）。
    """
    target = path.with_suffix(path.suffix + ".migrated")
    if target.exists():
        target = target.with_name(f"{target.name}.{int(time.time())}")
    path.rename(target)
    return target


def _ensure_migrated() -> None:
    """把旧的单文件 short_term.json 拆成一人一个文件（只跑一次，拆完改名存档）。"""
    global _migrated
    if _migrated:
        return
    _migrated = True
    if not MEMORY_FILE.exists():
        return
    data = _read_json(MEMORY_FILE)
    if not isinstance(data, dict):
        return
    n = 0
    try:
        for uid, hist in data.items():
            # 老数据两种形态都要搬：行列表，或整个 key 存成一个字符串（更早的遗留形态）
            if isinstance(hist, str):
                hist = [hist] if hist.strip() else []
            if not isinstance(hist, list) or not hist:
                continue
            f = _file_for(uid)
            if f.exists():        # 已经拆过就别覆盖（防分几次迁移时丢新数据）
                continue
            _write_json(f, hist)
            n += 1
        archived = archive_legacy_file(MEMORY_FILE)
        print(f"[记忆] 旧单文件已拆分：{n} 个会话 → {MEMORY_DIR}"
              f"（原件存为 {archived.name}）")
    except OSError as e:
        print(f"⚠️ 旧记忆拆分失败（会退回旧单文件读，不影响聊天）: {e}")


def use_storage(root) -> None:
    """把短期记忆整体指到 `root` 目录下（**测试/离线脚本专用**）。

    一次改齐三样（目录 / 旧单文件路径 / 迁移标志）——历史上只改 `MEMORY_FILE`
    等于没隔离；**只改 `MEMORY_DIR` 更糟**：`_ensure_migrated()` 会去拆真实那份
    `short_term.json`（拆完还改名）。要隔离就调这个，别自己 assign。
    """
    global MEMORY_DIR, MEMORY_FILE, _migrated
    root = Path(root)
    MEMORY_DIR = root / "short_term"
    MEMORY_FILE = root / "short_term.json"
    _migrated = True          # 临时目录里没有旧单文件要拆


def load_short_memory() -> dict:
    """**调试/兼容**用：把所有会话合并成一个 dict。

    生产路径**不用它**（那正是被拆掉的原因：每次都要读写全部）。分析脚本要看全量
    聊天记录请用 `chatlog`，这里只在排查记忆问题时手动看一眼。
    """
    _ensure_migrated()
    out = {}
    if MEMORY_DIR.exists():
        for f in MEMORY_DIR.glob("*.json"):
            v = _read_json(f)
            if isinstance(v, list) and v:
                out[f.stem] = v
    return out


def _entry_text(item) -> str:
    """取一行历史的纯文本。

    历史行有两种形态：旧数据的裸字符串，和新数据的 {"t": epoch, "text": "…"}。
    对外一律还原成字符串，调用方（core 的 ln[4:] 剥前缀、\n.join 拼接）无需知道存法。
    """
    if isinstance(item, dict):
        return str(item.get("text", ""))
    return str(item)


def get_user_history(user_id: str) -> list:
    """获取某用户的短期对话历史（最近 3 轮），一律返回字符串行。"""
    raw = _load_raw_history(user_id)
    return [_entry_text(it) for it in raw]


def get_user_history_entries(user_id: str) -> list[dict]:
    """原始历史条目（带 t / text / modality 的副本），供 native turns 渲染。

    和 `get_user_history_timed` 的区别：这里**不预先拼成字符串行**，
    调用方要自己决定「谁说的、带不带时间前缀、要不要转述」。
    """
    out = []
    for it in _load_raw_history(user_id):
        if isinstance(it, dict):
            out.append(dict(it))
        else:
            out.append({"t": None, "text": str(it)})
    return out


def _day_label(t: float) -> str:
    """历史行前的日期定性：今天/昨天/前天/MM-DD（更早）。"""
    try:
        day = datetime.date.fromtimestamp(float(t))
        today = datetime.date.fromtimestamp(time.time())
    except (TypeError, ValueError, OSError, OverflowError):
        return ""
    diff = (today - day).days
    if diff <= 0:
        return "今天"
    if diff == 1:
        return "昨天"
    if diff == 2:
        return "前天"
    return day.strftime("%m-%d")


def _timed_prefix(t) -> str:
    """一条历史的时间前缀：`[昨天 17:11｜28小时前]`（今天则 `[今天 16:02｜5小时前]`）。

    <90 秒的同一场对话不挂前缀（否则每行都顶个时刻，纯噪音；"没有前缀"= 就是现在）。
    """
    try:
        t = float(t)
    except (TypeError, ValueError):
        return ""
    g = humanize_gap(max(0.0, time.time() - t))
    if not g:
        return ""
    label = _day_label(t)
    if not label:
        return ""
    try:
        clock = time.strftime("%H:%M", time.localtime(t))
    except (OSError, OverflowError, ValueError):
        return ""
    return f"[{label} {clock}｜{g}前] "


def get_user_history_timed(user_id: str) -> list:
    """和 `get_user_history` 同样返回字符串行，但**隔了时间的行前面带发送时间**。

    例：
        [今天 20:55｜5分钟前] 用户：在吗
        [昨天 23:28｜22小时前] 灰泽满：睡了，你咋还不睡🧑‍🌾

    90 秒内的同一场对话不挂前缀（"没有前缀"就是现在）。

    为什么这么改（2026-11-08，598031963 实测）：
      旧前缀是「**距上一条**多久」，但读起来就是「距现在」——
      11-07 17:11 的「今天20:00不播了」在 21:15 显示成 `[3小时前]`，
      11-07 23:28 的「十一点半测麦」显示成 `[6小时前]`，
      模型把 **22~28 小时前**的计划当成了今晚，说「本来要睡，又精神了，就开一会儿测麦」。
      前缀语义与字面不一致时，模型一定按字面用。现在每行写**日期定性 + 时刻 + 距现在**，
      跨天和「今晚」的歧义在数据层就消掉了。

    没有时间戳的老数据（裸字符串）不给前缀，不猜。
    """
    raw = _load_raw_history(user_id)
    if not raw:
        return []
    out = []
    for it in raw:
        text = _entry_text(it)
        t = it.get("t") if isinstance(it, dict) else None
        # 消息形态（2026-11-13）：语音发出的那条在行首标 [语音]，文字不标（默认）。
        # 它和发送时间一样是**消息元数据**，不是她说的话；发送成功后由 chat_window 回写。
        modality = "[语音] " if isinstance(it, dict) and it.get("modality") == "voice" else ""
        out.append((_timed_prefix(t) if t is not None else "") + modality + text)
    return out


def _load_raw_history(user_id: str) -> list:
    """读某个会话的原始历史（保留 {t,text} 结构），供需要时间戳的调用方用。"""
    _ensure_migrated()
    hist = _read_json(_file_for(user_id))
    if hist is None and MEMORY_FILE.exists():
        # 兜底：万一旧单文件还没拆成功，仍能从里面读到这个会话（不影响聊天）
        legacy = _read_json(MEMORY_FILE)
        if isinstance(legacy, dict):
            hist = legacy.get(str(user_id))
    if isinstance(hist, str):
        return [hist] if hist else []
    return list(hist) if isinstance(hist, list) else []


def get_last_turn_gap_seconds(user_id: str) -> float | None:
    """距"上一轮对话"过去多少秒；没有历史或旧数据无时间戳 → None。

    用于注入"距上次聊天 X"——模型因此能分清"刚刚说的"和"三天前说的"。
    注意调用时机：本轮自己的话要等回复后才 append，所以此刻最后一条就是上一轮。
    """
    raw = _load_raw_history(user_id)
    if not raw:
        return None
    last = raw[-1]
    if not isinstance(last, dict):
        return None  # 旧数据（裸字符串）没有时间戳，这轮先不注入，等她再说一句就有
    try:
        return max(0.0, time.time() - float(last.get("t", 0)))
    except (TypeError, ValueError):
        return None


def _append_lines(user_id: str, lines: list) -> None:
    """往某会话的短期记忆尾部追加若干行（持锁 + 截断到窗口）。空串行自动丢掉。

    只读写**这一个会话的文件**（O(1)）——原来是把全部会话读出来整份写回去。
    """
    lines = [ln for ln in lines if ln]
    if not lines:
        return
    with _memory_lock:
        history = _load_raw_history(user_id)
        now = time.time()
        history.extend({"t": now, "text": ln} for ln in lines)
        _write_json(_file_for(user_id), history[-SHORT_MEMORY_LINES:])


def append_user_history(user_id: str, user_msg: str, reply: str,
                        user_label: str = "用户", reply_label: str = "灰泽满") -> None:
    """追加一轮对话到短期记忆（带时间戳），保留最近 N 条。全程持锁。

    `reply` 传空串 = **她这批没开口**（群聊接话门判定安静）。这时只记"群里说了什么"，
    不记一条空的"灰泽满："——她看到了、只是没接，下一轮判定和生成仍该看得到上下文。

    `user_label` / `reply_label`：群聊传 `"群聊"` / `"灰泽满（回甲）"`，
    让历史一眼看出这是群聊、她回的是谁（好几个群友不该糊成同一个“用户”，2026-10-23）。
    私聊用默认值，格式与以前完全一样。
    """
    _append_lines(user_id, [f"{user_label}：{user_msg}",
                            f"{reply_label}：{reply}" if reply else ""])


def count_consecutive_requests(user_id: str, current_msg: str, max_look: int = 10,
                               threshold: float = 0.6) -> int:
    """用户是不是在**连续第几次**要同一件事？返回"连上当前这条共几轮"（1 = 不是重复）。

    为什么需要它（2026-10-04 从真实聊天记录里发现）：
      她的招牌动作是「数遍数」（"第六遍""你今晚把'永远'用了三遍了"），
      但那只能数**同一条消息内**的重复；**跨轮的连续索要她完全看不见**——
      上下文只带最近 10 条，每轮她都当成"第一次被要"。
      后果：同一条弧线里她换着理由挡了 5 轮，然后在第 12 轮突然松口
      （3076669330 要"宝宝"、要语音那两段都是这样），
      松口之后又失去"我从没答应过"的立场。

    做法：拿当前消息和最近的历史里**用户侧**的每一条比（字符 bigram 重合），
          从最近往回数，连续相似的算一轮；一旦掉下阈值就停。
          **纯本地计算，不调 API。**

    ⚠️ 只回答"第几次"，**不回答"该不该答应"**——那是 behaviors 的事。
    """
    hist = get_user_history(user_id)
    if not hist or not (current_msg or "").strip():
        return 1
    prev = []
    for ln in hist:
        # 群聊历史是「群聊：甲：…」，私聊是「用户：…」；两种都算“对方说的话”。
        if ln.startswith(USER_LABELS):
            prev.append(ln[3:])
    if not prev:
        return 1

    def bg(s: str) -> set:
        s = re.sub(r"[^\u4e00-\u9fa5A-Za-z0-9]", "", s)
        return {s[i:i + 2] for i in range(len(s) - 1)}

    cur = bg(current_msg)
    if not cur:
        return 1
    n = 1
    for line in reversed(prev[-max_look:]):
        other = bg(line)
        if not other:
            break
        if len(cur & other) / min(len(cur), len(other)) < threshold:
            break
        n += 1
    return n


def append_bot_message(user_id: str, text: str) -> None:
    """只追加一条「她主动说的话」——**没有对应的用户消息**（主动发言/动态推送用）。

    为什么必须记（2026-09-29 用户反馈）：主动发出去的那条消息是机器人**自己用 API
    发出去的**，不会作为事件回到 `_handle_chat`，所以它**从来没进过记忆**。
    粉丝顺着那句回她（"这个好玩吗""你说的是哪个"）时，她的【最近对话记录】里
    根本没有那一句 → 完全不知道对方在说什么。

    ⚠️ 2026-10-14 起「她说过的话」**不再注入上下文**（见 `core.build_message_list`
    里那段注释）。这条记录本身**保留**——起手闸要拿它比对，L3 判"连续第几轮在要
    同一件事"也要看她前面答没答应。
    """
    text = (text or "").strip()
    if not text:
        return
    _append_lines(user_id, [f"灰泽满：{text}"])


def mark_last_bot_modality(user_id: str, modality: str = "voice",
                           *, reply_text: str | None = None) -> None:
    """把**最后一条她说的话**标成语音/文字形态（发送成功后回写）。

    为什么要回写而不是发送前标（2026-11-13）：语音决定发生在 handle_chat 返回之后，
    TTS 可能失败并回退文字。只有 send_voice 返回 True 才该标 voice；失败时不标
    （默认就是文字），避免留下“说过语音”的假记忆。

    `reply_text`：可选的兜底文案（生成失败）不会写进历史；传本轮实际发出去的文本，
    只有它和最后一条 bot 行一致时才标，避免把上一条历史误标成本轮语音。

    历史行是 `{t, text}`；这里只改最后一条 bot 行，用户行不动。老数据裸字符串跳过。
    """
    modality = str(modality or "").strip().lower()
    if modality not in ("voice", "text"):
        return
    expected = str(reply_text).strip() if reply_text is not None else None
    with _memory_lock:
        history = _load_raw_history(user_id)
        for it in reversed(history):
            if not isinstance(it, dict):
                continue
            if not is_bot_line(_entry_text(it)):
                continue
            if expected is not None and bot_line_text(_entry_text(it)) != expected:
                return
            if modality == "text":
                it.pop("modality", None)
            else:
                it["modality"] = modality
            _write_json(_file_for(user_id), history)
            return


# 历史行可能带时间前缀和形态标签：`[今天 16:02｜5小时前] [语音] 灰泽满：……`。
# 判断"谁说的"要先剥掉（self_speech / is_bot_line / bot_line_text 共用）。
_TIMED_PREFIX_RE = re.compile(
    r"^(?:\[(?:(?:今天|昨天|前天|\d{2}-\d{2}) [^\]]*|[^\]]{0,12}前|语音|文字)\]\s*)+"
)

# 对方发言的行首标签：私聊「用户：」，群聊「群聊：甲：…」（2026-10-23 起）。
USER_LABELS = ("用户：", "群聊：")

# 她自己发言的行首：私聊「灰泽满：」，群聊「灰泽满（回甲）：」。
_BOT_LINE_RE = re.compile(r"^灰泽满(?:（[^）]*）)?：")


def _strip_timed(line: str) -> str:
    return _TIMED_PREFIX_RE.sub("", line or "").lstrip()


def is_bot_line(line: str) -> bool:
    """这行历史是不是**她自己说的**（`灰泽满：…` / `灰泽满（回甲）：…`，行首可能带 [多久前] 前缀）。

    存在的意义：注入层要把她的那半边滤掉（2026-10-14 去自反馈），而"谁说的"这个
    约定住在 `append_user_history` / `append_bot_message` 里，所以判断也放这儿——
    别在调用方手写 `startswith("灰泽满：")`，那条前缀会漏（群聊还有「（回甲）」后缀）。
    """
    return bool(_BOT_LINE_RE.match(_strip_timed(line)))


def bot_line_text(line: str) -> str:
    """取她这行历史里**说的话本身**（剥掉时间前缀和「灰泽满（回甲）：」标签）。"""
    s = _strip_timed(line)
    m = _BOT_LINE_RE.match(s)
    return s[m.end():] if m else ""


__all__ = [
    "load_short_memory",
    "get_user_history",
    "get_user_history_timed",
    "get_user_history_entries",
    "get_last_turn_gap_seconds",
    "append_user_history",
    "append_bot_message",
    "mark_last_bot_modality",
    "is_bot_line",
    "bot_line_text",
    "humanize_gap",
    "use_storage",
    "PROJECT_ROOT",
]
