"""灰泽满 AI 聊天机器人插件入口。

模块结构：
- constants.py  路径 / API / 阈值常量
- injection.py  V14 注入模板的加载与渲染（块定义在 persona/injection/<序号_块名>/block.json）
- config.py     NoneBot 配置读取助手
- context_probe.py  时间/农历/天气感知
- persona.py    人格加载与语义行为匹配（trigger 向量缓存）
- memory.py     短期记忆（带锁）+ 长期记忆封装
- rag.py        直播记忆检索（余弦相似度）
- vision.py     视觉理解（默认 gemini，跟主模型同一条线路）
- core.py       消息处理主循环
- chat_window.py  读秒窗口（方案B：消息攒批，回复前统一读图+归纳）
- bili_bridge.py  B站直播/动态监听 + 私聊广播（启动时注册后台任务）
"""
import asyncio
import ast
import json
import mimetypes
import re
import time

from nonebot import get_driver, on_message, on_request, on_type
from nonebot.adapters.onebot.v11 import (
    Bot, Event, FriendRequestEvent, RequestEvent, NoticeEvent,
)

from .bg import spawn
from .constants import AUTO_ACCEPT_FRIEND, PROJECT_ROOT, AT_SELF_MARK
from .qq_faces import face_name
from . import bili_bridge  # noqa: F401  导入即注册启动时的后台监听任务
from . import weibo_bridge  # noqa: F401  导入即注册启动时的微博后台监听任务
from . import reminders  # noqa: F401  导入即注册启动时的定时提醒轮询
from . import chat_window
from . import video_info

chat = on_message(priority=10, block=True)

# ==================== 💓 心跳 + 连接信号（watchdog 自愈用） ====================
# 双信号，帮 watchdog 区分两种"死法"：
# - data/heartbeat   bot 进程心跳：每 30s touch，进程活着就一直在 → bot 崩溃检测
# - data/qq_alive    QQ 会话在线标记：只在 OneBot WebSocket 已连接时才 touch；
#                    连接一断就停更 → 假死（显示在线但收不到消息）检测
# - data/qq_offline  断连标记：on_bot_disconnect 时写时间戳，让 watchdog 快速感知
# 全部纯文件操作，无副作用，不依赖网络。
HEARTBEAT_FILE = PROJECT_ROOT / "data" / "heartbeat"
QQ_ALIVE_FILE = PROJECT_ROOT / "data" / "qq_alive"
QQ_OFFLINE_FILE = PROJECT_ROOT / "data" / "qq_offline"

# OneBot WS 连接状态（SnowLuma 作为 WS 客户端连到本 bot 的反向 WS）
_connected = {"state": False}
# QQ 账号在线状态：bot_offline/bot_online 通知事件是权威信号（被踢时 WS 可能还连着，
# 仅看 WS 状态会把"假死"误判为正常，所以必须双条件）
_account_online = {"state": True}


@get_driver().on_bot_connect
async def _on_bot_connect(bot: Bot) -> None:
    _connected["state"] = True
    _account_online["state"] = True
    try:
        QQ_OFFLINE_FILE.unlink(missing_ok=True)  # 连上了就清掉断连标记
    except OSError:
        pass


@get_driver().on_bot_disconnect
async def _on_bot_disconnect(bot: Bot) -> None:
    _connected["state"] = False
    try:
        QQ_OFFLINE_FILE.parent.mkdir(parents=True, exist_ok=True)
        # 已有被踢标记则保留（踢出优先于普通 WS 断开，别覆盖掉）
        if not QQ_OFFLINE_FILE.exists():
            QQ_OFFLINE_FILE.write_text("disconnect", "utf-8")
    except OSError:
        pass  # 写失败不影响 bot 运行


# QQ 账号被踢下线 / 恢复上线的通知事件（比 WS 断开更准确、更早）。
# 适配器没有专门的 bot_offline/bot_online 类，统一走 NoticeEvent 按 notice_type 分流。
account_notice = on_type(NoticeEvent, priority=1, block=False)


@account_notice.handle()
async def _on_account_notice(bot: Bot, event: NoticeEvent) -> None:
    if event.notice_type == "bot_offline":
        _account_online["state"] = False
        try:
            QQ_OFFLINE_FILE.parent.mkdir(parents=True, exist_ok=True)
            QQ_OFFLINE_FILE.write_text("bot_offline", "utf-8")
        except OSError:
            pass
    elif event.notice_type == "bot_online":
        _account_online["state"] = True
        try:
            QQ_OFFLINE_FILE.unlink(missing_ok=True)
        except OSError:
            pass


async def _heartbeat_loop() -> None:
    while True:
        try:
            HEARTBEAT_FILE.parent.mkdir(parents=True, exist_ok=True)
            HEARTBEAT_FILE.touch()
            if _connected["state"] and _account_online["state"]:
                QQ_ALIVE_FILE.touch()  # 连接 + 账号在线双条件才更新在线标记
        except OSError:
            pass  # 心跳写失败不影响 bot 运行
        await asyncio.sleep(30)


@get_driver().on_startup
async def _start_heartbeat() -> None:
    # bot 重启时若残留 qq_offline（上次被踢还没恢复），先保持离线标记，
    # 等真正的连接/bot_online 事件再翻转，避免重启窗口期误判在线
    if QQ_OFFLINE_FILE.exists():
        _account_online["state"] = False
    spawn(_heartbeat_loop())

# 自动通过好友申请：新加的绿冻立即变双向好友，B站推送才能到达（NapCat 无法给单向好友发消息）
friend_req = on_request(priority=1, block=False)


@friend_req.handle()
async def _auto_accept_friend(bot: Bot, event: RequestEvent):
    if not isinstance(event, FriendRequestEvent) or not AUTO_ACCEPT_FRIEND:
        return  # 群申请等不处理
    try:
        await bot.set_friend_add_request(flag=event.flag, approve=True, remark="")
        print(f"[好友申请] ✅ 已自动通过 user={event.user_id}")
    except Exception as e:
        print(f"[好友申请] ⚠️ 自动通过失败 user={event.user_id}: {e}")


# 一条消息最多收几张图：QQ 客户端自己的上限就是 9 张，超出的是异常消息
MAX_IMAGES_PER_MESSAGE = 9


def _extract_image_sources(msg) -> list[tuple[str, str]]:
    """取消息里**所有**图片的 (url, file) 列表。

    ⚠️ 必须返回全部：QQ 的"文字+多张图一起发"是**一条消息多个 image 段**。
    原来只 `return` 第一张，其余图片连源都没进攒批缓冲，对方发三张她只看得到一张。

    只取源不解析——真正的视觉解析推迟到回复前（chat_window._flush），
    这样"读图"是读整批的一部分，而不是消息一到就秒解析。
    """
    out = []
    for seg in msg:
        if seg.type == "image":
            out.append((seg.data.get("url") or "", seg.data.get("file") or ""))
            if len(out) >= MAX_IMAGES_PER_MESSAGE:
                break
    return out


def _extract_at_self(msg, event, is_group: bool = True) -> bool:
    """这条消息有没有 @ 她本人。**两道信号都要看，缺一不可。**

    ① **`event.to_me`**（适配器算好的）：`_check_at_me` 在 @ 落在**开头或结尾**时，
       会把那个 at 段**整个删掉**（然后置 `to_me=True`）——所以光看消息段**永远看不到**
       这种。踩坑（2026-09-27）：先加了段检测，"@她"还是被判成没点名，根因就在这：
       `@灰泽满 在吗` 恰好是最常见的写法，而它轮到我们处理时 at 段已经没了。
       ⚠️ 私聊的 `to_me` 是适配器**无条件**置的 True，所以**只在群聊认它**。
    ② **消息段**：@ 落在**中间**（"你们看 @她 这个"）时适配器不动它，段还在消息里。

    "@全体成员"（qq=all）不算——那是 @ 所有人，不是点她。
    """
    if is_group and getattr(event, "to_me", False):
        return True
    self_id = str(getattr(event, "self_id", "") or "")
    if not self_id:
        return False
    for seg in msg:
        if seg.type == "at" and str(seg.data.get("qq") or "").strip() == self_id:
            return True
    return False


def _extract_face_text(msg) -> str:
    """提取 QQ 内置表情（face）的含义文字；无 face 返回空串。

    face 段的 raw 里有 faceText（如 '/比爱心'），解析成可读含义，纯表情消息也能回。
    """
    for seg in msg:
        if seg.type != "face":
            continue
        raw = seg.data.get("raw")
        text = ""
        if isinstance(raw, dict):
            text = raw.get("faceText", "") or ""
        elif isinstance(raw, str) and raw.strip():
            try:
                d = ast.literal_eval(raw)  # python dict repr
                text = d.get("faceText", "") or ""
            except Exception:
                m = re.search(r'["\']faceText["\']\s*[:=]\s*["\']([^"\']*)["\']', raw)
                text = m.group(1) if m else ""
        if text:
            return text.lstrip("/")
        fid = seg.data.get("id")
        if fid is not None and fid != "":
            # 兜底：NapCat 没给 faceText 时，用 QQ 客户端自带的 id→名字表还原。
            # 否则会退化成"QQ表情6"，模型完全不知道那是什么表情（实测踩坑）。
            return face_name(fid) or f"QQ表情{fid}"
    return ""


# 被引用消息注入时的文本上限：引用是"指路"，不是把整条消息搬进来
QUOTE_TEXT_MAX = 80

# 内层转发最多往里展开几层（防炸/防环：每层都要再调一次 get_forward_msg）
_NESTED_FORWARD_MAX_DEPTH = 2

# 引用的消息**没有文字**时，用它是什么类型来指路。
# 不加这个映射的话，语音/转发卡片/文件这类引用会被**静默丢掉**——
# 缺少引用内容时，用类型提示保留所指对象。
_QUOTE_SEG_WHAT = {
    "image": "一张图", "face": "一个表情", "mface": "一张表情包",
    "record": "一条语音", "video": "一段视频", "file": "一个文件",
    "forward": "一条转发聊天记录", "json": "一张卡片", "music": "一首歌",
    "poke": "一个戳一戳", "dice": "一个骰子", "rps": "一次猜拳",
}

# 「只含这些段、又没有文字」的消息：给个占位提示，别让它**静默消失**
# （NapCat 对卡片类消息有时给 `json`/`file`/`video` 段——不在 _extract_forward_text 的
#  识别范围内，于是正文为空、又没有图，整条消息就一声不响地没了）
_UNKNOWN_SEG_HINT = dict(_QUOTE_SEG_WHAT, json="一张卡片（可能是分享/转发卡片）")

# 分享卡片（B站视频、新闻、音乐、小程序…）在 OneBot 里是 json/ark 段
_CARD_SEG_TYPES = ("json", "ark")
# 卡片文案的上限：卡片只是指路，不把整段文案灌进上下文
_CARD_TEXT_MAX = 80


def _clean_card_field(value, limit: int = _CARD_TEXT_MAX) -> str:
    if not isinstance(value, str):
        return ""
    text = " ".join(value.split())
    return text[:limit] + "…" if len(text) > limit else text


def _card_url(value) -> str:
    if not isinstance(value, str):
        return ""
    url = value.strip()
    if url.startswith("//"):
        url = "https:" + url
    elif not url.startswith(("http://", "https://")):
        url = f"https://{url}" if re.match(r"[\w.-]+\.[A-Za-z]{2,}(?:/|$)", url) else ""
    return url if url.startswith(("http://", "https://")) else ""


def _card_summary(raw) -> str:
    """把分享卡片的 ark JSON 还原成一句可读文本；认不出返回空串。

    NapCat 把 B站视频、新闻、音乐、小程序这类分享统一给成 `json` 段，
    `data.data` 是 QQ 客户端的 ark JSON——标题/描述/链接埋在 `meta` 下按卡片
    类型分的键里（detail_1=小程序、news=新闻、music=音乐…）。各类型形状不一，
    这里只认共同字段：title/desc + qqdocurl/jumpUrl/url。
    """
    if isinstance(raw, (bytes, bytearray)):
        raw = raw.decode("utf-8", "replace")
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return ""
        try:
            raw = json.loads(text, strict=False)
        except Exception:
            return ""
    if not isinstance(raw, dict):
        return ""

    meta = raw.get("meta")
    if isinstance(meta, dict):
        for kind, body in meta.items():
            if not isinstance(body, dict):
                continue
            title = _clean_card_field(body.get("title"))
            desc = _clean_card_field(body.get("desc"))
            url = next((u for key in ("qqdocurl", "jumpUrl", "url")
                        if (u := _card_url(body.get(key)))), "")
            if not (title or desc or url):
                continue
            if kind == "detail_1" and title:
                # 小程序卡片：title 是平台名（哔哩哔哩），正文标题在 desc
                content = f"{title}「{desc}」" if desc and desc != title else title
            else:
                content = " ".join(
                    part for part in (f"「{title}」" if title else "",
                                      desc if desc != title else "") if part
                )
            if url:
                content = f"{content} 链接：{url}" if content else f"链接：{url}"
            return content

    prompt = _clean_card_field(raw.get("prompt"))
    if prompt:
        return prompt
    return next((u for key in ("qqdocurl", "jumpUrl", "url")
                 if (u := _card_url(raw.get(key)))), "")


def _extract_card_text(segment) -> str:
    """取卡片段（json/ark）的可读摘要；不是卡片或认不出返回空串。"""
    if segment.type not in _CARD_SEG_TYPES:
        return ""
    data = segment.data if isinstance(segment.data, dict) else {}
    raw = data.get("data") if "data" in data else data
    return _card_summary(raw)


def _audio_attachment_name(segment) -> str:
    """从文件段取音频文件名。"""
    if segment.type != "file":
        return ""
    name = segment.data.get("name") or segment.data.get("file_name") or segment.data.get("file")
    if not isinstance(name, str):
        return ""
    name = name.strip()
    if not name.isprintable() or any(sep in name for sep in ("/", "\\")):
        return ""
    media_type, _ = mimetypes.guess_type(name)
    return name[:200] if media_type and media_type.startswith("audio/") else ""


def _extract_quote_text(event, forward_detail: str = "") -> str:
    """把"用户在引用哪条消息"还原成可注入的文本；没有引用返回空串。

    `forward_detail`：引用的那条**本身是转发卡片**时，由 `_quoted_forward_detail`
    取回来的内容摘要（引用的正文是空的，不给它的话"这样/那个"就没有指向）。

    **不用自己调 get_msg**：适配器在 `Bot.handle_event` 里对每条消息都跑过
    `_check_reply`（nonebot/adapters/onebot/v11/bot.py:22）——发现 reply 段就自动
    `get_msg(message_id=int(seg.data["id"]))`，结果挂在 `event.reply` 上，
    同时把 reply 段从 `event.message` 删掉（所以 extract_plain_text 看不到，得从这取）。

    **为什么要带"是谁说的"**：引用她自己的话 vs 引用另一个群友的话，她的反应完全不同
    （前者是"解释/defend 自己说过的话"，后者是"接别人的话"）。群聊里这点尤其要紧
    ——群记忆早就叮嘱过"别把不同的人当成同一个你"。
    """
    reply = getattr(event, "reply", None)
    if reply is None:
        # 有 reply 段、却没解析出 `event.reply`：适配器 `_check_reply` 在 get_msg 失败时
        # **只记一条 WARNING 就返回**，于是引用**静默消失**。不能让它消失——
        # 她看不到引的是什么就会答非所问（见 _QUOTE_SEG_WHAT 上的实测记录）。
        if "[CQ:reply" in (getattr(event, "raw_message", "") or ""):
            print("[引用] ⚠️ 引用了消息但没取到内容（适配器 get_msg 失败？）")
            return "[有人引用了一条消息问你，但内容没取到——看不懂就直接反问对方引的是什么]"
        return ""

    text = ""
    try:
        text = (reply.message.extract_plain_text() or "").strip()
    except Exception:
        text = ""
    if not text:
        # 兜底用 raw_message（CQ 串），但**必须先把 CQ 码剥掉**——
        # 否则会把 `[CQ:record,file=91257a….amr]` 这种丑代码原样注进上下文（实测漏过）
        text = re.sub(r"\[CQ:[^\]]*\]", "",
                      getattr(reply, "raw_message", "") or "").strip()
    if len(text) > QUOTE_TEXT_MAX:
        text = text[:QUOTE_TEXT_MAX] + "…"

    try:
        sender_id = str(reply.sender.user_id)
    except Exception:
        sender_id = ""
    if sender_id and sender_id == str(getattr(event, "self_id", "")):
        who = "灰泽满自己"          # 引用的是她自己说过的话
    elif sender_id and sender_id == str(event.get_user_id()):
        who = "对方自己"
    else:
        nick = ""
        try:
            nick = (reply.sender.nickname or "").strip()
        except Exception:
            pass
        who = f"另一个绿冻{nick}" if nick else "另一个绿冻"

    # 引用的那条还带了什么（图片/表情/类型）——不然模型只知道文字部分
    has_image, qface, whats, qcard = False, "", [], ""
    try:
        qface = _extract_face_text(reply.message)
        for seg in reply.message:
            if seg.type == "image":
                has_image = True
            elif seg.type in _CARD_SEG_TYPES and not qcard:
                qcard = _extract_card_text(seg)
            what = _QUOTE_SEG_WHAT.get(seg.type)
            # 表情有名字就更精确（"表情「可怜」"比"一个表情"有用），别重复列两遍
            if seg.type == "face" and qface:
                what = f"表情「{qface}」"
            if what and what not in whats:
                whats.append(what)
    except Exception:
        pass

    if not text:
        # 引用的不是文字（图/语音/转发卡片…）：没有正文可引，但**不能让引用整个丢失**。
        # 用"引的是什么类型"指路，她才知道该怎么接（曾静默丢弃 → 她只能反问"调成哪样啊"）。
        if qcard:
            return f"[引用{who}分享的卡片：{qcard}]"
        if not whats:
            return ""   # 引用了一条空消息（没有任何段），没什么可指路的
        # 引的是**转发卡片**时，forward_detail 是取回来的内容摘要——
        # 不给内容的话"这样/那个"就没有指向（实测踩坑见 _quoted_forward_detail）
        detail = f"（{forward_detail}）" if forward_detail else ""
        return f"[引用{who}发的{'、'.join(whats[:2])}{detail}]"

    extra = ""
    if has_image:
        extra += "（带图）"
    if qface:
        extra += f"（表情：{qface}）"
    return f"[引用{who}说的：「{text}」{extra}]"


def _flatten_forward_content(content) -> str:
    """把转发里一条消息的 content 拍成纯文本。

    各实现给的形状不一样（字符串 / 段数组 / Message 对象），所以三种都认。
    图片/表情拍成占位符——她要的是"知道聊了啥"，不需要图片字节。
    """
    if isinstance(content, str):
        return content.strip()
    if hasattr(content, "extract_plain_text"):      # nonebot Message 对象
        try:
            return (content.extract_plain_text() or "").strip()
        except Exception:
            return ""
    if isinstance(content, list):
        out = []
        for s in content:
            if not isinstance(s, dict):
                continue
            t = s.get("type")
            if t == "text":
                out.append(str((s.get("data") or {}).get("text", "")))
            elif t == "image":
                out.append("[图片]")
            elif t == "face":
                out.append("[表情]")
            elif t in _CARD_SEG_TYPES:
                card = _card_summary((s.get("data") or {}).get("data"))
                out.append(f"[卡片：{card}]" if card else "[卡片]")
            elif t == "forward":
                # ⚠️ 内层转发**必须留个痕迹**：旧实现什么都不加，于是"聊天记录里
                # 还套着一条聊天记录"时，内层内容**整段静默消失**——
                # 摘要只能写出"有人在群里发图并接话"这种空话（实测 2026-09-29）。
                # 正常情况下这段标记会被 `_expand_nested_forwards` 换成取回的内容。
                out.append("[转发的聊天记录]")
        return "".join(out).strip()
    return ""


def _nested_forward_ids(content) -> list:
    """挑出 content 里**内层转发**的 id（可多个）。段数组和 CQ 串两种形状都认。"""
    ids = []
    if isinstance(content, str):
        ids = re.findall(r"\[CQ:forward,[^\]]*id=([^,\]]+)", content)
    elif isinstance(content, list):
        for s in content:
            if isinstance(s, dict) and s.get("type") == "forward":
                fid = str((s.get("data") or {}).get("id") or "").strip()
                if fid:
                    ids.append(fid)
    return ids


async def _expand_nested_forwards(bot, content, depth: int = 0):
    """按原顺序展开内层聊天记录，达到深度上限时保留转发占位符。"""
    if depth >= _NESTED_FORWARD_MAX_DEPTH:
        return content
    nested_ids = _nested_forward_ids(content)
    if not nested_ids:
        return content
    if isinstance(content, str):
        out = content
        for fid in nested_ids:
            inner = await _fetch_nested(bot, fid, depth)
            out = out.replace(f"[CQ:forward,id={fid}]", inner, 1)
        return out
    if isinstance(content, list):
        out = []
        for s in content:
            if isinstance(s, dict) and s.get("type") == "forward":
                fid = str((s.get("data") or {}).get("id") or "").strip()
                out.append({"type": "text", "data": {"text": await _fetch_nested(bot, fid, depth)}})
            else:
                out.append(s)
        return out
    return content


async def _fetch_nested(bot, fid: str, depth: int) -> str:
    """取一层内层转发 → 文字（失败给一句说明，**绝不留空**）。"""
    try:
        sub = await bot.get_forward_msg(id=fid)
    except Exception as e:
        print(f"⚠️ 内层转发取回失败: {e}")
        return "［内层转发，但没取到内容］"
    inner = await _render_forward_deep(bot, sub, depth + 1)
    return f"［内层转发：{inner}］" if inner else "［内层转发，但里面没有文字内容］"


def _forward_nodes(resp):
    """兼容 OneBot 的单复数键、裸数组和 data 包装。"""
    if isinstance(resp, dict):
        nodes = resp.get("message") or resp.get("messages") or []
    elif isinstance(resp, list):
        nodes = resp
    else:
        return
    for node in nodes:
        if isinstance(node, dict):
            data = node.get("data") if isinstance(node.get("data"), dict) else node
            yield data, data.get("content") or data.get("message") or ""


def _forward_line(node: dict, content) -> str:
    text = _flatten_forward_content(content)
    if not text:
        return ""
    nick = str(node.get("nickname") or node.get("name") or "").strip()
    return f"{nick}：{text}" if nick else text


async def _render_forward_deep(bot, resp, depth: int = 0) -> str:
    """在线渲染先逐条展开内层转发，再按原顺序拼接非空行。"""
    lines = []
    for node, content in _forward_nodes(resp):
        expanded = await _expand_nested_forwards(bot, content, depth)
        if line := _forward_line(node, expanded):
            lines.append(line)
    return "\n".join(lines)


def _render_forward(resp) -> str:
    """离线渲染保留内层转发的占位符。"""
    lines = (_forward_line(node, content) for node, content in _forward_nodes(resp))
    return "\n".join(line for line in lines if line)


async def _fetch_forward_summary(bot, fid: str) -> tuple[bool, str]:
    """取回一条合并转发并摘要。返回 `(取到了吗, 摘要短语或失败说明)`。

    **直接转发 和 "引用一条转发" 共用这一份**——取回 / 渲染 / 摘要三步，
    两处各写一套必然漂（直接转发那条早就通了，引用那条一直漏着）。
    """
    try:
        resp = await bot.get_forward_msg(id=fid)
    except Exception as e:
        print(f"⚠️ 取转发内容失败: {e}")
        return False, "但没取到内容"
    # **用递归版**：里面还套着转发时把内层也取回来展开
    #（不展开的话内层内容会整段消失，摘要只剩空话——2026-09-29 实测踩坑）
    raw = await _render_forward_deep(bot, resp)
    if not raw:
        return False, "但里面没有文字内容"
    from .core import summarize_forward
    summary = await summarize_forward(raw)
    n = raw.count("\n") + 1
    print(f"[转发] 取回 {n} 条（含内层展开）→ 摘要 {len(summary)} 字")
    return True, (f"共 {n} 条：{summary}" if summary else f"共 {n} 条（内容较长没细看）")


def _first_forward_id(segments) -> str:
    """直接转发与引用转发都只读取第一张带有效 ID 的卡片。"""
    for segment in segments:
        if segment.type == "forward":
            fid = str(segment.data.get("id") or "").strip()
            if fid:
                return fid
    return ""


async def _quoted_forward_detail(event, bot) -> str:
    """引用的转发卡片没有纯文本，需取回摘要才能让「这样」等指代有落点。"""
    reply = getattr(event, "reply", None)
    if reply is None:
        return ""
    try:
        segments = list(reply.message)
    except Exception:
        return ""
    fid = _first_forward_id(segments)
    if not fid:
        return ""
    ok, inner = await _fetch_forward_summary(bot, fid)
    print(f"[转发] 引用里的转发：{'已取回' if ok else inner}")
    return inner


async def _extract_forward_text(event, bot) -> str:
    """只注入转发摘要，避免长聊天记录挤占上下文。"""
    try:
        segments = list(event.get_message())
    except Exception:
        return ""
    fid = _first_forward_id(segments)
    if not fid:
        return ""
    ok, inner = await _fetch_forward_summary(bot, fid)
    return f"[转发的聊天记录（{inner}）]" if ok else f"[转发了一条聊天记录，{inner}]"


@chat.handle()
async def _handle_chat(bot: Bot, event: Event):
    authored_order = time.monotonic_ns()
    user_id = event.get_user_id()
    self_id = str(getattr(event, "self_id", None) or getattr(bot, "self_id", None) or "")
    sender_id = getattr(getattr(event, "sender", None), "user_id", None)
    # 私聊回报可能在 user_id 里携带会话对端，sender 才是消息作者。
    if self_id and self_id in (str(user_id), str(sender_id)):
        return

    event_time = float(getattr(event, "time", 0) or time.time())
    msg = event.get_message()
    authored_text = msg.extract_plain_text().strip()
    parts = []
    for seg in msg:
        if seg.type == "text":
            parts.append(seg.data.get("text", ""))
        elif seg.type == "face" and (name := _extract_face_text((seg,))):
            parts.append(f"[表情：{name}]")
        elif seg.type in _CARD_SEG_TYPES and (card := _extract_card_text(seg)):
            parts.append(f"[对方分享了一张卡片：{card}]")
    user_msg = "".join(parts).strip()
    image_sources = _extract_image_sources(msg)

    # 顺序固定为点名、转发、引用、正文。私聊保留原始 authored_text 供意图判定。
    quote_text = _extract_quote_text(event, await _quoted_forward_detail(event, bot))
    forward_text = await _extract_forward_text(event, bot)
    is_private = getattr(event, "message_type", "private") == "private"
    at_self = _extract_at_self(msg, event, is_group=not is_private)
    context = (AT_SELF_MARK if at_self else "", forward_text, quote_text, user_msg)
    user_msg = " ".join(part for part in context if part)

    # 卡片、视频等没有正文的消息也要进窗口，避免后续追问丢失指代。
    if not user_msg and not image_sources:
        unknown = [seg for seg in msg
                   if seg.type not in ("text", "at", "reply", "image", "face")]
        if len(unknown) == 1 and (audio_name := _audio_attachment_name(unknown[0])):
            user_msg = f"[对方发来音频文件「{audio_name}」，未读取音频内容]"
        elif unknown:
            types = [seg.type for seg in unknown]
            what = "、".join(dict.fromkeys(_UNKNOWN_SEG_HINT.get(t, f"{t} 段") for t in types))
            print(f"[收到消息] ⚠️ 只含未识别的段 {types} → 注入占位提示（否则这条会静默消失）")
            user_msg = f"[对方发来{what}，但内容没能解析出来——看不懂就问他发了什么]"

    if not user_msg and not image_sources:
        return  # 真正空消息（无文字无图片无表情），不回复

    target_id = str(user_id if is_private else getattr(event, "group_id", ""))
    print(f"[收到消息] user={user_id}, msg={user_msg[:40]!r}, "
          f"img={len(image_sources)}张, "
          f"引用={'有' if quote_text else '无'}, "
          f"转发={'有' if forward_text else '无'}, "
          f"@={'有' if at_self else '无'}")

    # B站分享卡片/链接：趁读秒窗口在后台预取视频资料，回复前直接命中缓存
    if video_info.find_video_url(user_msg):
        spawn(video_info.prefetch(user_msg))

    # 读秒窗口（方案B）：攒批 + 静默后统一回复（含读图/归纳/分批发送）
    # target_id=会话标识（私聊=user_id，群聊=group_id），群聊按群攒批实现多人对话
    chat_window.enqueue(target_id, user_id, user_msg, image_sources, bot, is_private,
                        ts=event_time,
                        message_id=str(getattr(event, "message_id", "") or ""),
                        authored_text=authored_text, authored_order=authored_order,
                        quoted_message_id=str(getattr(getattr(event, "reply", None), "message_id", "") or "")
                        if is_private else "")
