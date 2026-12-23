"""单个 NoneBot 事件循环内的辅助请求调度与每轮耗时统计。"""
import asyncio
from collections import Counter
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from time import perf_counter


class PoolSlots:
    """所有文本、视觉客户端共用。在同一事件循环中选择和占位之间不让出执行权。"""

    def __init__(self):
        self.active = Counter()
        self.waiters = set()

    async def acquire(self, candidates, model_of, rank, total, per_model):
        while True:
            if sum(self.active.values()) < total:
                free = [i for i in candidates() if self.active[model_of(i)] < per_model]
                if free:
                    # candidates 已经随机打乱，分数相同时保留随机顺序。
                    i = min(free, key=lambda j: rank(j, self.active[model_of(j)]))
                    self.active[model_of(i)] += 1
                    return i
            ready = asyncio.get_running_loop().create_future()
            self.waiters.add(ready)
            try:
                await ready
            finally:
                self.waiters.discard(ready)

    def release(self, model):
        self.active[model] -= 1
        if not self.active[model]:
            del self.active[model]
        for waiter in self.waiters:
            if not waiter.done():
                waiter.set_result(None)


slots = PoolSlots()


@dataclass
class Turn:
    started: float
    aux_seconds: float = 0
    generation: float = 0
    done: bool = False


_turn = ContextVar("chat_timings", default=None)


def track_turn(*, window=False):
    """聊天窗口从读图前开始计时，直接调用 handle_chat 也可单独计时。"""
    def decorate(fn):
        @wraps(fn)
        async def run(*args, **kwargs):
            turn = _turn.get()
            token = None
            if window or turn is None or turn.done:
                turn = Turn(perf_counter())
                token = _turn.set(turn)
            try:
                return await fn(*args, **kwargs)
            finally:
                if not window and turn.generation:
                    end = perf_counter()
                    turn.done = True
                    print(f"[性能] 辅助请求累计 {turn.aux_seconds:.2f}s | "
                          f"回复前实际 {turn.generation - turn.started:.2f}s | "
                          f"生成及后处理 {end - turn.generation:.2f}s | "
                          f"合计 {end - turn.started:.2f}s")
                if token is not None:
                    _turn.reset(token)
        return run
    return decorate


def start_generation():
    turn = _turn.get()
    if turn:
        turn.generation = perf_counter()


def record_attempt(seconds):
    turn = _turn.get()
    if turn and not turn.generation:
        turn.aux_seconds += seconds


async def timed(label, work):
    start = perf_counter()
    try:
        return await work
    finally:
        elapsed = perf_counter() - start
        if elapsed >= 0.01:
            print(f"[性能] {label} {elapsed:.2f}s")


async def parallel(*jobs):
    """按输入顺序返回结果。发生未处理异常时停止同轮其余工作。"""
    tasks = [asyncio.create_task(timed(label, work)) for label, work in jobs]
    try:
        return await asyncio.gather(*tasks)
    finally:
        pending = [task for task in tasks if not task.done()]
        if pending:
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
