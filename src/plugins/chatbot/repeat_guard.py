"""私聊自动回复循环保护。计数跨读秒窗口，按账号隔离，重启清空。"""
from dataclasses import dataclass, field
from time import monotonic

LIMIT = 5
WINDOW = 15 * 60
PAUSE = 15 * 60


@dataclass
class _Streak:
    text: str
    events: list[tuple[float, str]] = field(default_factory=list)
    until: float = 0


_users: dict[str, _Streak] = {}
_next_sweep = 0.0


def paused(uid: str) -> bool:
    state = _users.get(str(uid))
    return bool(state and state.until > monotonic())


def block_incoming(uid: str, text: str, message_id: str) -> bool:
    """第 5 条开始静默。停聊期间不累计、不延长，也不发提示刺激对方自动回复。"""
    global _next_sweep
    uid = str(uid)
    now = monotonic()
    if now >= _next_sweep:
        for key, old in list(_users.items()):
            if old.until <= now and (not old.events or now - old.events[-1][0] >= WINDOW):
                del _users[key]
        _next_sweep = now + WINDOW
    if paused(uid):
        return True
    text = " ".join(text.split())
    if not text:
        _users.pop(uid, None)
        return False
    state = _users.get(uid)
    if not state or state.text != text:
        state = _users[uid] = _Streak(text)
    state.events = [(t, mid) for t, mid in state.events if now - t < WINDOW]
    if message_id and any(mid == message_id for _, mid in state.events):
        return True  # 同一事件重投，不能算新消息
    state.events.append((now, message_id))
    if len(state.events) < LIMIT:
        return False
    _users[uid] = _Streak("", until=now + PAUSE)
    print(f"[私聊] user={uid} 连续重复 {LIMIT} 次，暂停回复和主动推送 {PAUSE // 60} 分钟")
    return True
