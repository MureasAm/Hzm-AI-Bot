"""读秒窗口（方案B）：把同一用户几秒内的多条消息攒批，静默后统一回复。

架构（参考 Koishi 三模块）：
- 采集：__init__ 的处理器把每条消息 (text, image_sources) 交给 enqueue()
- 会话：enqueue 重置去抖定时器；用户停手超过随机读秒窗口（5~10s）才触发一次回复
- 回复：_flush 在回复前统一"读图 + 归纳"（作为读整批的一部分），再交给 handle_chat，
        复用分批发送（A）；发送中途用户插话 → 取消未发送的分段，优先回新消息

generation 计数用于区分代际：插话取消旧任务后，旧任务不会误清掉新任务正在用的窗口。
参数在 constants.py 配置（READ_WINDOW_MIN/MAX_SECONDS）。
"""
import asyncio
import random
import re
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from nonebot.adapters.onebot.v11 import Message, MessageSegment

from .bg import spawn
from .core import (
    handle_chat, summarize_batch, summarize_group_batch, _get_clients, _compose_record_msg,
    update_memory_v2_shadow_task, history_as_assistant_enabled,
)
from .config import set_llm_route, get_vision_client, aux_clients_or, get_voice_enabled
from .context_probe import message_time_prefix
from .memory import get_user_history, append_user_history, humanize_gap, mark_last_bot_modality
from .group_gate import should_reply_in_group, _addressed_to_her
from .chatlog import log_turn
from .stickers import pick_sticker, log_event
from .reply_style import (
    split_reply, split_delay, clean_reply, extract_group_reply_tag,
)
from .voice import should_voice, send_voice, voice_requested, _tts_text
from .songs import send_song
from . import aux_runtime
from . import preunderstanding
from . import repeat_guard
from .vision import describe_image_bytes, _read_image_bytes, image_kind, _normalize_image, _to_data_uri
from .constants import (
    READ_WINDOW_MIN_SECONDS, READ_WINDOW_MAX_SECONDS, SPLIT_REPLY_ENABLED,
    GROUP_EVENT_COOLDOWN, STICKER_COOLDOWN_TURNS, STICKER_RECENT_KEEP, PROJECT_ROOT,
    AT_SELF_MARK,
)
from . import group_memory
from . import reply_evidence
from . import self_speech
from . import session_memory
from . import video_info


class _UserWindow:
    """会话窗口（私聊=用户 / 群聊=整个群）：缓冲 + 去抖/发送任务 + 代际计数。

    target_id = 会话标识（私聊=user_id，群聊=group_id）——群的多人发言攒同一个窗口，
    这样 bot 参与整场群聊，而不是只跟单个人说话。
    """

    def __init__(self, target_id: str):
        self.target_id = target_id
        self.pending: list[tuple[str, str, list[tuple[str, str]]]] = []   # (sender_id, text, [(image_url, image_file), ...])
        # 与 pending 按下标对齐的元信息（ts / message_id）。不并进 tuple，
        # 是为了不打断现有测试/调用方对 pending 三元组的约定。
        self.pending_meta: list[dict] = []
        self.task: asyncio.Task | None = None      # 当前"窗口等待/发送"任务
        self.generation = 0                        # 每次 enqueue 自增
        self.committed_generation = -1             # 已提交的最新回复批次
        self.bot = None
        self.is_private = True
        # 表情包冷却**不放这里**——窗口空闲会被销毁，放这儿等于每次重置（见 _sticker_state 的注释）


_windows: dict[str, _UserWindow] = {}

# 图片字节缓存：enqueue 时立刻下载（rkey 时效内），flush 时直接用。
# 根治"读秒窗口攒批后 rkey 过期 → gchat.qpic.cn 400"（QQ 图链 rkey 时效很短）。
_image_bytes_cache: dict[str, bytes] = {}
_IMAGE_CACHE_MAX = 16


async def _eager_download(source: str) -> None:
    """收到消息立刻下载图片字节存缓存。失败留空，flush 走原逻辑兜底。"""
    if not source or not source.startswith(("http://", "https://")):
        return
    if source in _image_bytes_cache:
        return
    try:
        data = await _read_image_bytes(source)
        if data:
            if len(_image_bytes_cache) > _IMAGE_CACHE_MAX:
                _image_bytes_cache.clear()
            _image_bytes_cache[source] = data
    except Exception:
        pass  # 下载失败不阻塞，flush 时再试


def _combine_text(msgs) -> str:
    """合并本批文本（图片源不参与文本合并）。首元素为文本，兼容 (text, ...) 任意尾巴。"""
    return "\n".join(t for t, *_ in msgs if t.strip()).strip()


def _clean_group_record(text: str) -> str:
    """群聊记入短期记忆的版本：去掉内部 @ 标记和它后面的空格，别让模型从历史里抄标记。"""
    lines = []
    for line in (text or "").splitlines():
        line = line.replace(f"{AT_SELF_MARK} ", "").replace(AT_SELF_MARK, "").rstrip()
        if line.endswith("："):
            line += "（只 @ 了她）"
        lines.append(line)
    return "\n".join(lines).strip()


# 文字里**明确指图**的说法：这时候图片就是话题，不能丢。
_IMAGE_REF_RE = re.compile(
    r"这张图|这个图|这张截图|这个截图|这个表情包|表情包|图里|图中|图上|"
    r"上面这个|这个表情|看这个|你看这个|看图|这图"
)
# 问句/评价请求：文字在追问上一轮的话题，表情包通常只是反应。
_QUESTION_RE = re.compile(r"怎么|什么|为什么|如何|评价|觉得|呢|吗|哪|咋")


_MOOD_WORDS = (
    "无奈", "无语", "委屈", "得意", "卖萌", "撒娇", "尴尬", "害羞", "嫌弃", "崩溃",
    "开心", "难过", "生气", "震惊", "疑惑", "期待", "害怕", "疲惫", "敷衍", "得逞",
    "累", "困", "笑", "哭", "可爱",
)


def _mood_words(desc: str, limit: int = 2) -> str:
    """从视觉描述里按出现顺序抽情绪词（最多 limit 个）。抽不到返回空串。"""
    found = [(desc.find(w), w) for w in _MOOD_WORDS if w in desc]
    out = []
    for _, w in sorted(found):
        if w not in out:
            out.append(w)
        if len(out) >= limit:
            break
    return "/".join(out)


def _plain_note(note: str) -> str:
    """把 `_image_note` 的呈现还原成**记录/兜底**用的普通文字。

    "[图片：X]" → "X"；"[表情包：无奈]" → "表情包，无奈"。短期记忆里那行是
    「用户：…（附图：X）」，带着方括号会和记录模板的括号打架。
    """
    note = (note or "").replace(chr(10), " ")
    if note.startswith("[图片："):
        return note[len("[图片："):].rstrip("]")
    if note.startswith("[表情包"):
        return note.strip("[]").replace("：", "，")
    return note


def _image_note(text: str, desc: str) -> str:
    """一张图在**用户消息里**怎么呈现（2026-10-30 改成三档）。

    - 纯图 / 极短非问句 / 文字明确指了图 → 完整描述（表情包本身就是内容）
    - 文字 + 表情包 → `[表情包：无奈]` 这种**只带情绪词**的短标签
    - 图里是灰泽满本人 → 短标签写成 `[表情包·灰泽满本人：得意]`

    为什么不一刀切丢（旧规则 2026-10-19 的教训反过来）：文字+表情包整段丢掉，
    就看不见"用户是想给她看 / 让她评价"和"用户在用表情包表达自己心情"这两种真需求；
    而整段保留又会劫持话题（实测：聊小说时发「怎么评价」+虫子表情包，她去评价虫子）。
    折中点是**只留情绪词、不留描述里的名词**——旧翻车的根子正是那个名词变成了话题。
    """
    desc = (desc or "").replace(chr(10), " ").strip()   # 描述是两行（标签+内容），内联时压成一行
    if image_kind(desc) != "表情包":
        return f"[图片：{desc}]"
    # 图里是她自己：**不压缩**。实测（2026-10-30）同一句"怎么评价"+她的表情包，
    # 完整描述回来的那句是"不就是灰泽满周五下午的状态嘛"——比短标签的"这表情包吗"活多了；
    # 而且这种图本来就在聊她，不存在"把别人的话题劫走"的风险。
    if "灰泽满本人" in desc:
        return f"[图片：{desc}]"
    t = (text or "").strip()
    if not t or _IMAGE_REF_RE.search(t) or (len(t) <= 4 and not _QUESTION_RE.search(t)):
        return f"[图片：{desc}]"
    mood = _mood_words(desc)
    return f"[表情包：{mood}]" if mood else "[表情包]"


# 群聊发送者昵称缓存：(group:user) → 昵称
# ⚠️ 这行被误删过一次（2026-10-30 线上 NameError：`name '_sender_name_cache' is not defined`）——
# 当时把 `_keep_image_desc` 整段替换掉时，把函数**后面**的这行声明一起带走了，
# 单测没抓到是因为群聊用例都 monkeypatch 了 `_get_sender_name`。**改这段代码时别整段删到下一个 def。**
_sender_name_cache: dict[str, str] = {}


async def _get_sender_name(bot, group_id: str, user_id: str) -> str:
    """取群成员昵称（缓存 + 失败用短 id 兜底），群聊组装时标注"谁在说话"。"""
    key = f"{group_id}:{user_id}"
    if key in _sender_name_cache:
        return _sender_name_cache[key]
    name = f"绿冻{str(user_id)[-4:]}"  # 兜底：短 id
    try:
        info = await bot.get_group_member_info(group_id=int(group_id), user_id=int(user_id))
        n = (info or {}).get("card") or (info or {}).get("nickname") or ""
        if n:
            name = n
    except Exception:
        pass
    _sender_name_cache[key] = name
    if len(_sender_name_cache) > 300:
        _sender_name_cache.clear()
    return name


async def _load_image_bytes_src(bot, image_url: str, image_file: str) -> bytes | None:
    """把图片源（url + NapCat file）读成字节；失败返回 None。"""
    if not image_url and not image_file:
        return None
    if image_url:
        data = _image_bytes_cache.get(image_url)
        if data is None:
            try:
                print(f"[视觉] 下载图片: {image_url[:100]}")
                data = await _read_image_bytes(image_url)
            except Exception as e:
                print(f"⚠️ URL 下载失败（尝试本地缓存兜底）: {e}")
                data = None
        if data:
            return data
    if image_file:
        try:
            info = await bot.get_image(file=image_file)
            local = (info or {}).get("file") or ""
            if local and Path(local).exists():
                print(f"[视觉] 读本地缓存: {local}")
                return Path(local).read_bytes()
            u2 = (info or {}).get("url") or ""
            if u2 and u2 != image_url:
                print(f"[视觉] file→url 兜底: {u2[:100]}")
                return await _read_image_bytes(u2)
        except Exception as e:
            print(f"⚠️ 图片 file 兜底失败: {e}")
    return None


async def _describe_image_src(bot, image_url: str, image_file: str) -> str:
    """把图片源解析成视觉描述（旧看图链路；仅 PREUNDERSTANDING=0 时使用）。"""
    data = await _load_image_bytes_src(bot, image_url, image_file)
    if not data:
        return ""
    return await describe_image_bytes(get_vision_client(), data)


def enqueue(target_id: str, sender_id: str, text: str,
            image_sources: list[tuple[str, str]], bot, is_private: bool,
            *, ts: float | None = None, message_id: str = "", quoted_message_id: str = "",
            authored_text: str | None = None, authored_order: int | None = None) -> None:
    """采集一条消息进缓冲，重置读秒窗口。

    窗口按 target_id（私聊=user_id，群聊=group_id）开——群成员发言攒同一个窗口。
    群内闲聊也攒批：群现场注入 + 轻量群记忆帮她分辨在场和该接谁的话。
    sender_id 记录发言者，群聊组装时带发送者标签。
    图片：**一条消息可以带多张**（文字+多图一起发是 QQ 的常见形态），
    每张的 url 优先（rkey 新鲜时急切缓存），file 留给 CDN 失败时读本地兜底。
    """
    if not text.strip() and not image_sources:
        return
    if is_private:
        # 只数对方自己写的正文，不把引用、卡片占位符或不同配图当成复读。
        body = text if authored_text is None else authored_text
        if repeat_guard.block_incoming(target_id, "" if image_sources else body, message_id):
            win = _windows.get(target_id)
            if win and win.is_private and repeat_guard.paused(target_id):
                win.generation += 1
                win.pending.clear()
                win.pending_meta.clear()
                if win.task:
                    win.task.cancel()
                _windows.pop(target_id, None)
            return
    win = _windows.setdefault(target_id, _UserWindow(target_id))
    win.generation += 1
    gen = win.generation
    win.bot = bot
    win.is_private = is_private
    # 私聊/群聊统一：整窗口攒批、读秒后一起回（群=回整场群聊）
    win.pending.append((sender_id, text, list(image_sources)))
    win.pending_meta.append({
        "ts": float(ts) if ts is not None else time.time(),
        "message_id": str(message_id or ""),
        "quoted_message_id": str(quoted_message_id or ""),
        "authored_text": text if authored_text is None else authored_text,
        "authored_order": time.monotonic_ns() if authored_order is None else authored_order,
    })
    if len(win.pending) > 30:
        cut = len(win.pending) - 30
        del win.pending[:cut]
        del win.pending_meta[:cut]
    for url, _ in image_sources:
        if url:
            spawn(_eager_download(url))
    if win.task:
        win.task.cancel()
    win.task = asyncio.create_task(_process(win, gen))


async def _process(win: _UserWindow, gen: int) -> None:
    """读秒窗口：静默够时长才回复；被插话取消则静默退出。"""
    try:
        # 读秒窗口：随机 5~10s，模拟真人打字回复的不固定停顿
        await asyncio.sleep(random.uniform(READ_WINDOW_MIN_SECONDS, READ_WINDOW_MAX_SECONDS))
        await _flush(win)
    except asyncio.CancelledError:
        pass
    finally:
        if win.task is asyncio.current_task():
            win.task = None
        if gen == win.generation and not win.pending:
            _windows.pop(win.target_id, None)  # 空闲清理


@aux_runtime.track_turn(window=True)
async def _flush(win: _UserWindow) -> None:
    """回复前统一"读图 + 归纳"（作为读整批的一部分），再生成并分批发送回复。"""
    if not win.pending:
        return
    # 用量分账：这条链路上的所有 LLM 调用（归纳 / 接话门 / 主回复 / 表情包 / 记忆提取…）
    # 都算在这条通道上。设在最前面是因为**归纳和接话门在 handle_chat 之前**——
    # 而它们恰恰是群聊多出来的那两次调用，正是要量的东西（见 config._ROUTE）。
    set_llm_route("群" if not win.is_private else "私")
    # ⚠️ 先取快照，**不要**把 pending 清空。这一批什么时候算“处理完”？
    #    回复真的生成并记入短期记忆之后才从 pending 里删（_commit_batch）。
    #    新消息取消生成时，未提交的输入仍应保留给下一批。
    msgs = list(win.pending)
    # 与 msgs 对齐的元信息；测试里手工设置 pending 时没有 meta，用空 dict 兜底。
    metas = [win.pending_meta[i] if i < len(win.pending_meta) else {} for i in range(len(msgs))]
    # 引用/转发取回可能乱序入队。按 QQ 时间及同秒的入口次序一起排正文、图片和元信息。
    ordered = sorted(zip(msgs, metas), key=lambda pair: (pair[1].get("ts") or 0,
                                                         pair[1].get("authored_order") or 0))
    msgs, metas = zip(*ordered)
    turn_id = uuid4().hex if win.is_private else ""
    # 语音可能在下一轮之后才发完，相处偏好仍按本轮开始的时间处理。
    preference_observed_at = datetime.now() if turn_id else None
    bot = win.bot
    is_private = win.is_private
    incoming = tuple(
        {"message_id": meta.get("message_id") or "", "t": meta.get("ts"), "text": text}
        for (_, text, _), meta in zip(msgs, metas)
    ) if turn_id else ()
    quoted_message_ids = tuple(dict.fromkeys(
        meta["quoted_message_id"] for meta in metas if meta.get("quoted_message_id")
    )) if turn_id else ()
    my_gen = win.generation   # 起跑时的代际；后面用它判断"我是否已被新消息取代"
    incoming_saved = False

    def _commit_batch() -> None:
        """提交批次，并持久化用户端已经收到的消息。"""
        nonlocal incoming_saved
        del win.pending[:len(msgs)]
        del win.pending_meta[:len(msgs)]
        win.committed_generation = my_gen
        if turn_id:
            try:
                session_memory.clear_last_song(win.target_id)
            except OSError as e:
                print(f"⚠️ 唱歌回执清理失败: {e}")
            incoming_saved = reply_evidence.record_incoming(
                win.target_id, turn_id, user_transcript, incoming=incoming,
            )

    # 读图：PREUNDERSTANDING 开启时不再单独调用视觉模型；图片交给理解前置和文字一起读。
    u_image_mode = preunderstanding.enabled()
    image_inputs: list[str] = []

    async def _parse(src: tuple[str, str]) -> str:
        u, f = src
        if not u and not f:
            return ""
        desc = await _describe_image_src(win.bot, u, f)
        return desc or "灰泽满收到一张图片，但暂时没看清里面的内容"  # 兜底保证可回

    jobs = [(i, src) for i, (_, _, srcs) in enumerate(msgs) for src in srcs]

    async def load_names():
        # 群成员信息与识图无依赖。按发言人去重，不并发轰炸 QQ 适配器。
        senders = dict.fromkeys(s for s, text, images in msgs if text.strip() or images)
        return {s: await _get_sender_name(win.bot, win.target_id, s) for s in senders}

    async def read_images():
        # 同批相同的 (url, file) 只识别一次。按原位置展开，保留复读和各自的配文。
        sources = dict.fromkeys(src for _, src in jobs)
        descriptions = await asyncio.gather(*(_parse(src) for src in sources))
        by_source = dict(zip(sources, descriptions))
        return [by_source[src] for _, src in jobs]

    async def read_image_uris():
        sources = dict.fromkeys(src for _, src in jobs)

        async def one(src):
            data = await _load_image_bytes_src(win.bot, *src)
            if not data:
                return ""
            try:
                normalized = await asyncio.to_thread(_normalize_image, data)
            except Exception as e:
                print(f"⚠️ 图片解码/转码失败（忽略）: {e}")
                return ""
            return _to_data_uri(normalized, "image/jpeg")

        values = await asyncio.gather(*(one(src) for src in sources))
        return dict(zip(sources, values))

    sender_names = {}
    if u_image_mode:
        if not win.is_private:
            uri_by_src, sender_names = await aux_runtime.parallel(
                ("加载图片", read_image_uris()), ("群成员信息", load_names()))
        else:
            uri_by_src = await read_image_uris()
        descs = [[] for _ in msgs]
        index_by_src: dict[tuple[str, str], int] = {}
        for i, (_, _text, srcs) in enumerate(msgs):
            for src in srcs:
                uri = uri_by_src.get(src) or ""
                if not uri:
                    descs[i].append("[图片加载失败]")
                    continue
                if src not in index_by_src:
                    index_by_src[src] = len(image_inputs) + 1
                    image_inputs.append(uri)
                descs[i].append(f"[图{index_by_src[src]}]")
        all_descs = [d for ds in descs for d in ds]
        parsed = [(s, t, list(ds)) for (s, t, _), ds in zip(msgs, descs)]
        full = [(s, t, list(ds)) for (s, t, _), ds in zip(msgs, descs)]
    else:
        if not win.is_private:
            results, sender_names = await aux_runtime.parallel(
                ("批量识图", read_images()), ("群成员信息", load_names()))
        else:
            results = await read_images()
        descs = [[] for _ in msgs]
        for (i, _), d in zip(jobs, results):
            if d:
                descs[i].append(d)
        all_descs = [d for ds in descs for d in ds]
        # 给模型看的呈现（可能被压成情绪短标签）vs 给归纳/日志用的完整描述：
        parsed = [(s, t, [_image_note(t, d) for d in ds])
                  for (s, t, _), ds in zip(msgs, descs)]     # (sender, text, [图片呈现...])
        full = [(s, t, ds) for (s, t, _), ds in zip(msgs, descs)]  # 完整描述（归纳/日志用）

    # 组装：
    # · 私聊 = 原始 transcript + 给本轮模型看的带时间版本（图片按顺序内联）
    # · 群聊 = 纯「昵称：文本」（图片按顺序内联）+ 一条**系统元信息**说明本批谁点名了她。
    #   ⚠️ 2026-10-21 改：原来把 `[对灰泽满]/[未点名]` 直接写进用户消息，模型偶尔会把
    #   标记原样吐出来（实测 2/216 条群回复带了 `[未点名]`）。**标记不该出现在用户消息里**——
    #   换成系统侧的【本批点名情况】，用户消息保持干净，模型没有可抄的标记。
    #   点名判定仍复用接话门的 `_addressed_to_her`（@ / 引用她 / 直呼名字），确定性、可回归。
    id_to_name = {}
    combined = ""
    user_transcript = ""
    timed_user_transcript = ""
    group_address_note = ""
    batch_addressed = False
    group_items: list[tuple[str, str, str]] = []   # (昵称, 文本, 图片描述) → 对话线归纳
    reply_to = ""                                  # 她这句在回谁（历史里标「灰泽满（回X）」）
    group_refs: dict[int, dict] = {}
    if win.is_private:
        combined = _combine_text([(t, ds) for _, t, ds in parsed])
        event_bodies = []
        timed_events = []
        for (_, text, image_notes), meta in zip(parsed, metas):
            body = "\n".join(part for part in (text.strip(), *image_notes) if part)
            if body:
                event_bodies.append(body)
                timed_events.append(message_time_prefix(meta.get("ts")) + body)
        user_transcript = "\n".join(event_bodies)
        timed_user_transcript = "\n".join(timed_events)
    else:
        lines, plain_lines, addressed_lines = [], [], []
        addressed_speakers = []
        last_speaker = ""
        line_no = 0
        for idx, ((s, t, ds), (_, _, fds)) in enumerate(zip(parsed, full)):
            meta = metas[idx] if idx < len(metas) else {}
            text = t.strip()
            if not text and not ds:
                continue
            name = sender_names[s]
            last_speaker = name
            if text:
                id_to_name[s] = name
            addressed = _addressed_to_her(text)   # @ 已被 __init__ 变成 AT_SELF_MARK
            batch_addressed = batch_addressed or addressed
            # 模型看到的用户消息也要干净：把内部的 @ 标记换成中性说法（点名情况另由系统元信息给）
            shown = text.replace(AT_SELF_MARK, "").strip() or ("（只 @ 了她）" if addressed else "")
            body = " ".join(([shown] if shown else []) + list(ds))
            line_no += 1
            # 每条带本地编号 + 相对时间：群聊里旧消息被唤醒后当成刚发生，是高频翻车点。
            # <90 秒不显示时间（同一批内没必要），只有跨批次/断线重连才会出现。
            ts = meta.get("ts")
            age = humanize_gap(time.time() - float(ts)) if ts else ""
            age_part = f"（{age}前）" if age else ""
            lines.append(f"[{line_no}] {name}{age_part}：{body}")
            group_refs[line_no] = meta
            # 归纳用**中性版**（`shown`）：内部 @ 标记不该进对话线，否则会被归纳成
            # 「有人@了灰泽满」再注入回去，模型有了可复述的标记来源。
            group_items.append((name, shown, "；".join(fds)))
            if text:
                plain_lines.append(f"{name}：{text}")
            if addressed:
                said = shown or "（只 @ 了她 / 发了图）"
                addressed_lines.append(f"{name}说「{said[:60]}」")
                addressed_speakers.append(name)
        combined = "\n".join(plain_lines).strip()
        user_transcript = "\n".join(lines).strip()
        if id_to_name:
            group_memory.upsert_members(win.target_id, id_to_name)
        # ⚠️ **未点名时不注入任何“没点名”的信息**（2026-10-23）。旧版会注一句
        #    「本批无人点名灰泽满：以上都是群友在互相聊」——模型于是把这句话复述成
        #    「没点我，灰泽满才不管」「（群里没人 @ 灰泽满，保持潜水）」这类元回复。
        #    安静与否由接话门决定；她这边只需要知道「有人在跟她说话」这个**正向**事实。
        if addressed_lines:
            group_address_note = "；".join(addressed_lines[:3])
        reply_to = addressed_speakers[-1] if addressed_speakers else last_speaker

    vision_desc = ("；".join(n for _, _, ds in parsed for n in ds) if u_image_mode else
                   "；".join(_plain_note(n) for _, _, ds in parsed for n in ds))
    img_count = len(image_inputs) if u_image_mode else sum(len(ds) for _, _, ds in parsed)
    print(f"[读秒] {'群' if not win.is_private else '私聊'}={win.target_id} "
          f"攒批 {len(msgs)} 条 → 回复" + (f"（含 {img_count} 张图）" if img_count else ""))

    # 归纳：私聊整批（含图片描述）给模型做理解提示；群聊换成**带发言人的对话线**——
    # 群里有好几个人，只归纳“说了什么”不够，得知道谁在对谁说、停在哪句话头上，
    # 她才能接在同一条线上（2026-10-23，见 docs/历史/交接文档.md）。
    batch_summary = ""
    group_thread_note = ""
    if win.is_private:
        if not preunderstanding.enabled():
            batch_summary = await summarize_batch([(t, "；".join(ds)) for _, t, ds in full])
    else:
        group_thread_note = await summarize_group_batch(group_items)
    # 群近况写入群记忆（有冷却，防碎碎念刷爆；只记有信息量的归纳）
    if not win.is_private and group_thread_note:
        g = group_memory.get_group(win.target_id)
        last_t = (g.get("events") or [{}])[0].get("t", 0.0) if g.get("events") else 0.0
        if time.time() - last_t >= GROUP_EVENT_COOLDOWN:
            group_memory.add_event(win.target_id, group_thread_note)

    # 群聊接话判定：群友不是每条都接，攒批安静下来时先问一句"这批要不要开口"。
    # **私聊不过门**——被人直接找来必回，那是另一回事。
    # 判定不接时：不生成、不发送，但**仍把这一批记进短期记忆**（只记用户侧）——
    # 她"看到了、只是没说"；不记的话下一轮判定看不到上下文，她就会开始"装作知道上文"。
    if not win.is_private:
        deepseek_client, _ = aux_clients_or(_get_clients)   # 接话门走辅助链（2026-10-29）
        hist = "\n".join(get_user_history(win.target_id)[-8:])
        if not await should_reply_in_group(deepseek_client, hist, combined,
                                           thread_note=group_thread_note):
            append_user_history(win.target_id, _clean_group_record(combined), "",
                                user_label="群聊")
            _commit_batch()   # 这批已经“处理”了（只记不发），不能留给下一轮重判
            print(f"[读秒] 群={win.target_id} 这批不接，只记不发")
            return

    # 群聊的 user_transcript 带批次标记（给模型看）；**短期记忆记干净版**——
    # 批次级标记不该被当成"对话历史"喂回去（record_text，见 core.handle_chat）。
    record_kwargs = {}
    if win.is_private:
        record_kwargs["authored_text"] = _combine_text(
            (meta.get("authored_text", text),) for (_, text, _), meta in ordered
        )
    else:
        # 内部 @ 标记也不进历史（模型会照抄）；历史只留干净的「昵称：文本」
        record_kwargs["record_text"] = _compose_record_msg(_clean_group_record(combined), vision_desc)
    group_batch_note = (f"本批 {len(msgs)} 条"
                        if not win.is_private and len(msgs) >= 2 else "")
    # 长期偏好反馈（“以后都用语音 / 别发语音 / 别发表情”）：在本轮生成前落到会话，
    # 这样【当前状态】和语音判定都能立刻看到。当前轮“发条语音”仍由主模型标记决定。
    try:
        session_memory.note_modality_feedback(win.target_id, combined)
    except Exception as e:
        print(f"⚠️ 动作偏好记录失败（忽略）: {e}")
    # B站视频分享：读秒窗口里已由 __init__ 预取，这里命中缓存；没预取到就现查。
    # 作为独立系统资料注入，不并进用户原话/短期记忆。
    video_context = await video_info.enrich_text(combined)
    reply = await handle_chat(win.target_id, combined, vision_desc=vision_desc,
                              image_inputs=image_inputs if u_image_mode else None,
                              batch_summary=batch_summary, is_group=not win.is_private,
                              user_transcript=user_transcript,
                              timed_user_transcript=timed_user_transcript,
                              video_context=video_context,
                              group_addressed=(True if win.is_private else batch_addressed),
                              group_address_note=group_address_note,
                              group_thread_note=group_thread_note,
                              group_batch_note=group_batch_note,
                              reply_to=reply_to if not win.is_private else "",
                              quoted_message_ids=quoted_message_ids,
                              defer_memory=win.is_private,
                              can_suggest_sticker=lambda topic: not _sticker_block_reason(
                                  _sticker_state.get(win.target_id), topic),
                              **record_kwargs)
    # 先读动作元数据，之后的正文清洗会把 Reply 变成普通字符串。
    actions = getattr(reply, "actions", {}) or {}
    reply_mid = ""
    if not win.is_private and reply:
        reply, raw_index = extract_group_reply_tag(reply)
        index = actions.get("group_reply_index", raw_index)
        reply_mid = str(group_refs.get(index, {}).get("message_id") or "")
    song = actions.get("song") if is_private else None
    song_offer = is_private and actions.get("song_offer")
    memory_context = getattr(reply, "memory_context", None) if turn_id else None
    memory_text = (memory_context or {}).get("user_text") or user_transcript
    reply = str(reply) if song_offer else clean_reply(reply)
    acknowledged: list[str] = []
    evidence_complete = True
    finalized = False
    finalize_in_media = False

    def _acknowledge(text: str, part_index: int, modality: str = "text",
                     message_id: str = "") -> None:
        nonlocal evidence_complete
        if not turn_id:
            return
        acknowledged.append(text)
        recorded = reply_evidence.record_part(
            win.target_id, turn_id, part_index, text,
            user_text=memory_text, incoming=() if incoming_saved else incoming, modality=modality,
            message_id=message_id or "",
        )
        evidence_complete = evidence_complete and recorded

    def _finish_memory(*, voice: bool = False) -> None:
        nonlocal finalized
        if not memory_context or finalized:
            return
        finalized = True
        delivered = "\n".join(acknowledged)
        try:
            if song is None or win.committed_generation == my_gen:
                append_user_history(win.target_id, memory_text, delivered)
                if voice and delivered:
                    mark_last_bot_modality(win.target_id, "voice", reply_text=delivered)
        except Exception as e:
            print(f"⚠️ 短期记忆写入失败（忽略）: {e}")
        if delivered and self_speech.enabled() and not history_as_assistant_enabled():
            spawn(self_speech.prewarm(delivered))
        spawn(update_memory_v2_shadow_task(
            win.target_id, memory_text, delivered, memory_context["session_id"],
            reminder_hint=memory_context.get("reminder_hint") if delivered else None,
            source_turn_id=turn_id if ((acknowledged and evidence_complete)
                                       or (not delivered and incoming_saved)) else "",
            delivery_verified=bool(delivered),
            authored_text=record_kwargs.get("authored_text"),
            preference_observed_at=preference_observed_at,
        ))

    if song is not None and win.generation != my_gen:
        return

    if not reply and song is None:
        # 未点名的群聊批次，模型输出的是“没点我/保持潜水”式元回复 → 这批就当没接。
        # handle_chat 已经只记了用户侧（不记这句元回复），这里不发送、不落聊天记录。
        _commit_batch()
        _finish_memory()
        print(f"[读秒] {'群' if not win.is_private else '私聊'}={win.target_id} 这轮选择不说话")
        return

    # 聊天诊断保留本轮拟发全文；发出证据在每段确认后单独写。
    log_turn(win.target_id, not win.is_private, combined, reply,
             images=all_descs, batch_messages=len(msgs), reply_evidence_turn_id=turn_id)
    _commit_batch()   # 从这里开始即使被取消也不能重答这一批

    async def _send_voice_with_evidence() -> bool:
        # 用户插话可以取消外层 _flush，发送确认及其记忆提交随这条语音一起跑完。
        try:
            voice_ok = await send_voice(bot, win.target_id, is_private, reply)
            if voice_ok:
                _acknowledge(_tts_text(reply), 0, modality="voice")
                _finish_memory(voice=True)
            return voice_ok
        finally:
            if finalize_in_media:
                _finish_memory()

    async def _send_song_with_evidence() -> bool:
        try:
            if win.generation != my_gen:
                return False
            try:
                song_ok = await send_song(bot, win.target_id, song)
            except Exception as e:
                print(f"⚠️ 唱歌音频发送失败: {e}")
                song_ok = False
            kind = "song_full" if song.mode == "full" else "song_clip"
            if song_ok:
                label = "[唱歌片段]"
                if song.mode == "full":
                    label = "[歌曲文件]" if song.as_file else "[唱歌完整版]"
                _acknowledge(f"{label}《{song.title}》", len(acknowledged), modality="song")
                # 发出后用户可能已聊到下一轮，较早批次的确认只保留在发送证据。
                if win.committed_generation == my_gen:
                    try:
                        session_memory.add_last_action(win.target_id, kind, song.title)
                    except OSError as e:
                        print(f"⚠️ 唱歌回执写入失败: {e}")
            else:
                session_memory.log_action_event(win.target_id, kind, song.title, ok=False)
            return song_ok
        finally:
            if finalize_in_media:
                _finish_memory()

    try:
        # 群里的原生引用由文字发送完成。其余回复按会话偏好选语音。
        voice_ok = False
        if not reply_mid and song is None and not song_offer and should_voice(reply, force=(
            voice_requested(combined) or bool(actions.get("voice"))
            or session_memory.voice_preference_active(win.target_id)
        )):
            if win.generation != my_gen:
                print("[读秒] 语音：已被新消息取代，跳过合成")
                return
            voice_task = spawn(_send_voice_with_evidence())
            try:
                voice_ok = await asyncio.shield(voice_task)
            except asyncio.CancelledError:
                finalize_in_media = not voice_task.done()
                raise
            if get_voice_enabled():
                if voice_ok and not turn_id:
                    mark_last_bot_modality(win.target_id, "voice", reply_text=reply)
                session_memory.log_action_event(win.target_id, "voice", ok=voice_ok)

        if not voice_ok and reply:
            if song_offer:
                # 备选名单一次送达，保留曲名中的括号和符号。
                parts = [reply]
            else:
                parts = split_reply(reply) if SPLIT_REPLY_ENABLED else [reply]
                parts = [clean_reply(part) for part in parts]
            for i, part in enumerate(parts):
                if i == 0 and reply_mid:
                    message_id = await _send(win, part, reply_mid=reply_mid)
                else:
                    message_id = await _send(win, part)
                _acknowledge(part, i, message_id=message_id)
                if i + 1 < len(parts):
                    await asyncio.sleep(split_delay(part))

        if song is not None and win.generation == my_gen:
            song_task = spawn(_send_song_with_evidence())
            try:
                song_ok = await asyncio.shield(song_task)
            except asyncio.CancelledError:
                finalize_in_media = not song_task.done()
                raise
            if not song_ok and win.generation == my_gen:
                failure = "这段没发出去。"
                if song.mode == "full":
                    failure = "整首的文件没发出去。" if song.as_file else "整首没发出去。"
                message_id = await _send(win, failure)
                _acknowledge(failure, len(acknowledged), message_id=message_id)
    finally:
        if not finalize_in_media:
            _finish_memory()

    # 语音或文字发完以后，才尝试补一张表情包。
    if reply:
        await _maybe_send_sticker(win, reply, context=combined,
                                  preferred_group=str(actions.get("sticker") or ""))


# 表情包冷却状态：**必须按 target_id 持久，不能挂在 _UserWindow 上**。
# 踩坑：放在 _UserWindow 上时，窗口一空闲就被销毁（_windows.pop），下次重建
# 两个字段都回到初始值 —— 而私聊里每轮之间**必然有静默**，所以每次都重建，
# **冷却形同虚设**。表现成"睡觉话题每次都会发那张眠了"。
# （同一个坑还让 recent 永远是空 —— 跨轮防重复也一起失效。）
# `recent` 里存的是**类别**（不是单张）：同一类可能有好几张图（委屈 3 张、
# 无语无奈 4 张），按单张去重挡不住"换一张还是同一个味道"（用户 2026-10-04 定）。
_sticker_state: dict[str, dict] = {}


def _sticker_st(target_id: str) -> dict:
    return _sticker_state.setdefault(
        target_id, {"turns": STICKER_COOLDOWN_TURNS, "recent": [],
                    "sent": False, "topic": None})


def _sticker_block_reason(state: dict | None, topic: str) -> str:
    if state is None:
        return ""
    if state.get("sent") and state.get("topic") == topic:
        return "topic_used"
    if state["turns"] < STICKER_COOLDOWN_TURNS:
        return "cooldown"
    return ""


async def _maybe_send_sticker(win: _UserWindow, reply: str,
                              context: str = "", preferred_group: str = "") -> None:
    """双闸：同一话题只发一张 + 发过之后 5 轮内不再发。

    - 话题闸：同一 `topic_since` 已经发过 → 跳过。只有换话题才解除。
    - 轮次闸：任何一次发送后 `STICKER_COOLDOWN_TURNS=5` 轮内不再问模型；
      即使几十秒内换了话题，也挡住（2026-10-24 用户定，实测话题探测会几十秒切一次）。
    - 两闸是 AND：两条都满足才可能发。
    """
    st = _sticker_st(win.target_id)
    kind = "private" if win.is_private else "group"
    topic = str(session_memory.get_session(win.target_id).get("topic_since") or "")
    if st.get("topic") != topic:
        # 新话题：解除“同话题一张”，但 **turns 不重置**，5 轮闸继续生效
        st["topic"] = topic
        st["sent"] = False
    blocked = _sticker_block_reason(st, topic)
    if blocked:
        if blocked == "cooldown":
            st["turns"] += 1
        log_event(blocked, session=win.target_id, kind=kind)
        return
    deepseek_client, zhipu_client = aux_clients_or(_get_clients)
    # 语境给表情包模型：只看 reply 时它不知道对面刚说了什么/什么情绪，
    # 只能判断“这句话像不像委屈”，判断不了“该不该安慰”。（2026-11-11 试点）
    ctx_parts = []
    if context:
        ctx_parts.append(f"用户刚说：{context[:200]}")
    _topic = str(session_memory.get_session(win.target_id).get("topic") or "").strip()
    if _topic:
        ctx_parts.append(f"当前话题：{_topic}")
    _mood = session_memory.mood_note(win.target_id)
    if _mood:
        ctx_parts.append(_mood.replace("【用户此刻的情绪】", "情绪：", 1).strip())
    # avoid 传**全部**最近发过的**类别**（不只最近 1 个）：光防"连着发"不够，
    # 用户报的是"同类"太频繁 —— 换个话题回来还会撞上同一类。
    hit = await pick_sticker(deepseek_client, reply, avoid_groups=st["recent"],
                             session=win.target_id, kind=kind, zhipu_client=zhipu_client,
                             context="\n".join(ctx_parts),
                             preferred_group=preferred_group)
    if not hit:
        st["turns"] += 1
        return
    img = MessageSegment.image(file=_to_qq_image(hit["file"]))
    try:
        if win.is_private:
            await win.bot.send_private_msg(user_id=win.target_id, message=img)
        else:
            await win.bot.send_group_msg(group_id=win.target_id, message=img)
        print(f"[表情包] 已发送 {hit['id']}［{hit.get('group', '')}］")
        session_memory.add_last_action(win.target_id, "sticker",
                                       str(hit.get("group") or hit["id"]))
        log_event("sent", session=win.target_id, kind=kind, sticker=hit,
                  why=str(hit.get("_source") or "llm"))
    except Exception as e:
        print(f"⚠️ 表情包发送失败（忽略）: {e}")
        session_memory.add_last_action(
            win.target_id, "sticker", str(hit.get("group") or hit["id"]), ok=False)
        log_event("sent_failed", session=win.target_id, kind=kind, sticker=hit, why=str(e))
    st["turns"] = 0
    st["sent"] = True
    st["topic"] = topic
    st["recent"] = ([hit.get("group") or hit["id"]] + st["recent"])[:STICKER_RECENT_KEEP]


def _to_qq_image(rel_path: str) -> str:
    """本地图片 → 合法的 file URL。

    和语音同一个坑：必须 `/` 正斜杠 + `file:///` 三斜杠，反斜杠版不是合法 URL。
    """
    p = (PROJECT_ROOT / rel_path).resolve()
    return "file:///" + p.as_posix()


async def _send(win: _UserWindow, content: str, reply_mid: str = "") -> str:
    """按私聊/群聊路由发送；群聊带 reply_mid 时首段变成引用回复。"""
    message = Message(MessageSegment.text(content)) if win.is_private else Message(content)
    if reply_mid and not win.is_private:
        try:
            message = Message(MessageSegment.reply(int(reply_mid))) + message
        except (TypeError, ValueError):
            pass
    if win.is_private:
        result = await win.bot.send_private_msg(user_id=win.target_id, message=message)
    else:
        result = await win.bot.send_group_msg(group_id=win.target_id, message=message)
    return str(result.get("message_id") or "") if isinstance(result, dict) else ""
