"""Developer-only audit and bounded replay helpers for Memory V2.

The default audit is aggregate-only.  Raw source excerpts require both an
explicit user partition and ``--show-source``.  Historical replay reads only
private chat turns and writes derived shadow data under the gitignored
``outputs/memory_v2`` directory.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import time
import tempfile
from collections import Counter
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator

try:  # direct script via run_tool.py
    import _common
except ModuleNotFoundError:  # imported as scripts.memory_v2_tool in tests/tools
    from . import _common

# 回放要 import `src.plugins.chatbot.memory_v2`，而 run_tool 只把 scripts/ 加进 sys.path
# ——项目根得自己补（其他离线脚本如 regression_test 也是这么做的）。
# 不补就会 `ModuleNotFoundError: No module named 'src'`（这个命令以前没跑通过）。
import sys as _sys  # noqa: E402

if str(_common.PROJECT_ROOT) not in _sys.path:
    _sys.path.insert(0, str(_common.PROJECT_ROOT))


DEFAULT_STATE_FILE = _common.PROJECT_ROOT / "user_memory" / "memory_v2_shadow.json"
DEFAULT_REPLAY_DIR = _common.OUTPUTS_DIR / "memory_v2"
MAX_REPLAY_LIMIT = 5000


def redact_user_id(user_id: str) -> str:
    digest = hashlib.sha256(str(user_id).encode("utf-8")).hexdigest()[:10]
    return f"user-{digest}"


def load_state(path: Path) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"schema_version": 2, "users": {}}
    if not isinstance(data, dict) or not isinstance(data.get("users"), dict):
        return {"schema_version": 2, "users": {}}
    return data


def _redact_source(memory: dict, show_source: bool) -> dict:
    copied = json.loads(json.dumps(memory, ensure_ascii=False))
    source = copied.get("source")
    if isinstance(source, dict) and not show_source:
        source["excerpt"] = "[redacted]"
    copied.pop("session_ids", None)
    return copied


def build_audit_report(
    state: dict,
    *,
    user_id: str | None = None,
    show_source: bool = False,
) -> dict:
    users = state.get("users") if isinstance(state, dict) else {}
    users = users if isinstance(users, dict) else {}
    if user_id is not None:
        partition = users.get(str(user_id)) or {}
        memories = partition.get("memories") if isinstance(partition, dict) else []
        memories = memories if isinstance(memories, list) else []
        return {
            "user": redact_user_id(user_id),
            "updated_at": partition.get("updated_at") if isinstance(partition, dict) else None,
            "memories": [_redact_source(m, show_source) for m in memories if isinstance(m, dict)],
        }

    by_kind: Counter[str] = Counter()
    by_status: Counter[str] = Counter()
    total = 0
    for partition in users.values():
        if not isinstance(partition, dict):
            continue
        for memory in partition.get("memories") or []:
            if not isinstance(memory, dict):
                continue
            total += 1
            by_kind[str(memory.get("kind") or "unknown")] += 1
            by_status[str(memory.get("status") or "unknown")] += 1
    return {
        "schema_version": state.get("schema_version", 2),
        "users": len(users),
        "memories": total,
        "by_kind": dict(sorted(by_kind.items())),
        "by_status": dict(sorted(by_status.items())),
    }


def positive_limit(value: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("limit 必须是正整数") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("limit 必须大于 0")
    if parsed > MAX_REPLAY_LIMIT:
        raise argparse.ArgumentTypeError(f"limit 不能超过 {MAX_REPLAY_LIMIT}")
    return parsed


def iter_private_turns(paths: Iterable[Path], *, limit: int) -> Iterator[dict]:
    yielded = 0
    for path in paths:
        try:
            handle = Path(path).open("r", encoding="utf-8")
        except OSError:
            continue
        with handle:
            for line in handle:
                if yielded >= limit:
                    return
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict) or record.get("kind") != "private":
                    continue
                session = str(record.get("session") or "").strip()
                user_text = str(record.get("user") or "").strip()
                reply = str(record.get("reply") or "").strip()
                if not session or not user_text or not reply:
                    continue
                yielded += 1
                yield record


# 只保留真实真人会话：session 必须是 QQ 号（纯数字），且不是 QA/联调脚本造的假会话。
_SYNTHETIC_RE = re.compile(r"^\s*(?:问题|人物)\s*\d|^\s*回答\s*[:：]|[\r\n]\s*(?:问题|人物)\s*\d")


def looks_synthetic(text: str) -> bool:
    return bool(_SYNTHETIC_RE.search(text or ""))


def iter_turns_by_user(paths, *, limit: int, per_user: int) -> Iterator[dict]:
    """按会话轮转取历史私聊：每人最多 ``per_user`` 条，铺开到多人（默认回放只吃前几个文件）。

    一个会话一个文件（2026-10-09 起），按 mtime 顺序轮转，保证 A/B 覆盖多个人而不是一个人。
    （2026-10-12 从已删的 `memory_ab.py` 搬来——它是通用读 chat_log 的活儿，跟 v1 无关。）
    """
    yielded = 0
    for path in paths:
        if yielded >= limit:
            return
        if not Path(path).stem.isdigit():  # 跳过 `u4` 这类联调/测试会话
            continue
        try:
            handle = Path(path).open("r", encoding="utf-8")
        except OSError:
            continue
        taken = 0
        with handle:
            for line in handle:
                if yielded >= limit or taken >= per_user:
                    break
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(record, dict) or record.get("kind") != "private":
                    continue
                session = str(record.get("session") or "").strip()
                user_text = str(record.get("user") or "").strip()
                reply = str(record.get("reply") or "").strip()
                if not session or not user_text or not reply:
                    continue
                if looks_synthetic(user_text):
                    continue
                yielded += 1
                taken += 1
                yield record


def order_paths_by_activity(paths) -> list[Path]:
    """按私聊条数降序排会话文件——记忆层对"常来的用户"才有意义。

    默认（mtime / 文件名）顺序会把统计摊在一堆只聊过几句的人身上，两路都抽不出东西。
    （2026-10-12 从已删的 `memory_ab.py` 搬来。）
    """
    def private_lines(path: Path) -> int:
        if not Path(path).stem.isdigit():
            return -1  # 非 QQ 号会话（联调/测试）排到最后
        try:
            with Path(path).open("r", encoding="utf-8") as handle:
                return sum(1 for line in handle if '"private"' in line)
        except OSError:
            return 0

    return sorted(paths, key=private_lines, reverse=True)


def _resolve_inputs(raw_paths: list[str] | None) -> list[Path]:
    if raw_paths:
        return [Path(value) for value in raw_paths]
    log_dir = _common.DATA_DIR / "chat_log"
    # 2026-10-09 起聊天落盘**按会话分文件**（`<QQ号>.jsonl`），
    # 所以不能再 glob `chat*.jsonl`（那只匹配拆分前那个单文件，会静默回放 0 条）。
    return sorted(log_dir.glob("*.jsonl"), key=lambda path: path.stat().st_mtime)


def _safe_replay_dir(path: Path) -> Path:
    resolved = Path(path).resolve()
    output_root = _common.OUTPUTS_DIR.resolve()
    if resolved != output_root and output_root not in resolved.parents:
        raise ValueError("回放产物只能写入 outputs/ 目录")
    return resolved


def run_audit(args) -> None:
    state = load_state(Path(args.state))
    report = build_audit_report(
        state,
        user_id=args.user,
        show_source=bool(args.show_source),
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


@contextmanager
def isolated_memory_dirs():
    """CLI only. Keep auxiliary stores out of the live profile, even on failed replays."""
    from src.plugins.chatbot import daily_memory, event_memory

    daily, events = daily_memory._DEFAULT_STORE, event_memory.EVENT_DIR
    with tempfile.TemporaryDirectory() as tmp:
        try:
            daily_memory._DEFAULT_STORE = daily_memory.DailyStore(Path(tmp) / "daily")
            event_memory.EVENT_DIR = Path(tmp) / "events"
            yield
        finally:
            daily_memory._DEFAULT_STORE, event_memory.EVENT_DIR = daily, events


async def replay(
    *,
    paths: list[Path],
    limit: int,
    out_dir: Path,
) -> dict:
    """Replay historical private turns into an isolated shadow store."""
    from openai import AsyncOpenAI

    # Runtime modules expect a configured NoneBot driver, but this tool does not
    # load the chatbot plugin or start a bot connection.
    import nonebot

    try:
        nonebot.get_driver()
    except ValueError:
        nonebot.init()

    from src.plugins.chatbot.memory_v2 import ShadowMemoryStore, extract_and_ingest

    api_key = _common.get_api_key("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("未检测到 OPENAI_API_KEY")
    out_dir = _safe_replay_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # 每次回放都是"从头重建"：store 会 *加载* 已存在的 state_file 再往上叠，
    # 不清空就会把上一次回放的产物当既有记忆，重复回放/换提示词对比全是脏数据。
    for stale in (out_dir / "replay_shadow.json", out_dir / "replay_audit.jsonl"):
        if stale.exists():
            stale.unlink()
    store = ShadowMemoryStore(
        state_file=out_dir / "replay_shadow.json",
        audit_file=out_dir / "replay_audit.jsonl",
    )

    turns = 0
    accepted = 0
    client = AsyncOpenAI(api_key=api_key, base_url=_common.get_openai_base_url())
    try:
        with isolated_memory_dirs():
            for record in iter_private_turns(paths, limit=limit):
                turns += 1
                try:
                    timestamp = float(record.get("t") or 0)
                except (TypeError, ValueError):
                    timestamp = 0
                observed_at = datetime.fromtimestamp(timestamp) if timestamp > 0 else datetime.now()
                # Six-hour evidence buckets are only used by offline replay.
                scope = f"{record['session']}:{int(timestamp // (6 * 3600)) if timestamp else turns}"
                items = await extract_and_ingest(
                    client=client,
                    model=_common.get_model_name(),
                    store=store,
                    user_id=str(record["session"]),
                    user_text=str(record["user"]),
                    assistant_text=str(record["reply"]),
                    session_id=scope,
                    observed_at=observed_at,
                )
                accepted += len(items)
    finally:
        await client.close()

    report = build_audit_report(load_state(out_dir / "replay_shadow.json"))
    report.update({"turns_replayed": turns, "accepted_updates": accepted})
    (out_dir / "replay_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def run_replay(args) -> None:
    paths = _resolve_inputs(args.input)
    report = asyncio.run(replay(
        paths=paths,
        limit=args.limit,
        out_dir=Path(args.out_dir),
    ))
    print(json.dumps(report, ensure_ascii=False, indent=2))


# ==================== 用真实聊天记录重建 v2 真实库 ====================

REAL_AUDIT_FILE = _common.PROJECT_ROOT / "user_memory" / "memory_v2_audit.jsonl"


def density_gate(msg: str) -> bool:
    """这条消息值不值得提取（和线上 v1 的密度门控一致）：太短 / 纯表情 → 跳过。"""
    text = (msg or "").strip()
    if not text or len(text) < 4:
        return False
    return not (text.startswith("[表情：") and text.endswith("]"))


async def rebuild(*, paths, limit: int | None = None, gate: bool = True) -> dict:
    """用真实聊天记录**重建** v2 记忆库（写真实 `user_memory/`，先备份旧库再覆盖）。

    这就是设计文档 §五 的"回放重建"：v2 的条目**从真实证据长出来**（带证据 / 时间 /
    隐私闸门 / 作废），而不是把 v1 的自由文本卡机械搬过去。
    成本 = 每个过门控的轮一次提取调用（全量约 4000 次）。
    """
    from openai import AsyncOpenAI

    import nonebot

    try:
        nonebot.get_driver()
    except ValueError:
        nonebot.init()

    from src.plugins.chatbot.memory_v2 import ShadowMemoryStore, extract_and_ingest

    api_key = _common.get_api_key("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("未检测到 OPENAI_API_KEY")
    client = AsyncOpenAI(api_key=api_key, base_url=_common.get_openai_base_url())

    from src.plugins.chatbot.constants import ZHIPU_BASE_URL

    zhipu_key = _common.get_api_key("ZHIPU_API_KEY")
    zhipu = AsyncOpenAI(api_key=zhipu_key or "missing", base_url=ZHIPU_BASE_URL,
                        max_retries=0, timeout=90) if zhipu_key else None

    # 覆盖前先备份旧库（真实数据，别无声抹掉）。
    if DEFAULT_STATE_FILE.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        DEFAULT_STATE_FILE.replace(DEFAULT_STATE_FILE.with_name(f"memory_v2_shadow.json.bak-{stamp}"))
    for stale in (DEFAULT_STATE_FILE, REAL_AUDIT_FILE):
        if stale.exists():
            stale.unlink()
    store = ShadowMemoryStore(state_file=DEFAULT_STATE_FILE, audit_file=REAL_AUDIT_FILE)

    turns = 0
    accepted = 0
    try:
        for record in iter_private_turns(paths, limit=limit or 10**9):
            user_text = str(record.get("user") or "")
            if gate and not density_gate(user_text):
                continue
            turns += 1
            if turns % 200 == 0:
                print(f"[rebuild] 已处理 {turns} 轮 / 累计 {accepted} 条…", flush=True)
            try:
                timestamp = float(record.get("t") or 0)
            except (TypeError, ValueError):
                timestamp = 0
            observed_at = datetime.fromtimestamp(timestamp) if timestamp > 0 else datetime.now()
            scope = f"{record['session']}:{int(timestamp // (6 * 3600)) if timestamp else turns}"
            try:
                items = await extract_and_ingest(
                    client=client,
                    model=_common.get_model_name(),
                    store=store,
                    user_id=str(record["session"]),
                    user_text=user_text,
                    assistant_text=str(record.get("reply") or ""),
                    session_id=scope,
                    observed_at=observed_at,
                    zhipu_client=zhipu,
                )
                accepted += len(items)
            except Exception as exc:  # 单轮失败不影响整体重建
                print(f"[rebuild] 一轮失败（跳过）: {exc!r}")
    finally:
        await client.close()
        if zhipu is not None:
            await zhipu.close()

    report = build_audit_report(load_state(DEFAULT_STATE_FILE))
    report.update({"turns_rebuilt": turns, "accepted_updates": accepted})
    return report


def run_rebuild(args) -> None:
    paths = _resolve_inputs(args.input)
    report = asyncio.run(rebuild(paths=paths, limit=args.limit, gate=not args.no_gate))
    print(json.dumps(report, ensure_ascii=False, indent=2))


# ==================== 按用户增量更新（2026-11-08） ====================

def iter_turns_for_users(paths, users, *, days: int | None = None,
                         limit: int | None = None) -> Iterator[dict]:
    """只取指定用户的私聊轮次；days=None 表示全量历史。"""
    wanted = {str(u) for u in users}
    cut = time.time() - days * 86400 if days else None
    yielded = 0
    for record in iter_private_turns(paths, limit=10**9):
        if str(record.get("session") or "") not in wanted:
            continue
        try:
            t = float(record.get("t") or 0)
        except (TypeError, ValueError):
            t = 0
        if cut is not None and t and t < cut:
            continue
        if limit is not None and yielded >= limit:
            return
        yielded += 1
        yield record


async def refresh_users(*, paths, users, days: int | None = None,
                        limit: int | None = None, gate: bool = True,
                        store=None) -> dict:
    """按用户增量更新 V2 + 事件库（**不清库、不备份覆盖**）。

    和 `memory-rebuild` 的区别：
    - 只处理指定用户，不抹掉其他人的记忆；
    - 用现有 store 叠加，不删文件；
    - 走线上的 `worth_extracting` 门控，并把 zhipu client 传给提取器，让新事件生成向量。
    """
    from openai import AsyncOpenAI

    import nonebot

    try:
        nonebot.get_driver()
    except ValueError:
        nonebot.init()

    from src.plugins.chatbot.memory_v2 import (ShadowMemoryStore, extract_and_ingest,
                                              worth_extracting)
    from src.plugins.chatbot.constants import ZHIPU_BASE_URL
    from src.plugins.chatbot import event_memory

    api_key = _common.get_api_key("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("未检测到 OPENAI_API_KEY")
    client = AsyncOpenAI(api_key=api_key, base_url=_common.get_openai_base_url(),
                         max_retries=0, timeout=90)
    zhipu_key = _common.get_api_key("ZHIPU_API_KEY")
    zhipu = AsyncOpenAI(api_key=zhipu_key or "missing", base_url=ZHIPU_BASE_URL,
                        max_retries=0, timeout=90) if zhipu_key else None
    store = store or ShadowMemoryStore()
    model = os.environ.get("MEMORY_EXTRACT_MODEL") or _common.get_model_name()
    stats = {str(u): {"turns": 0, "accepted": 0, "events": 0} for u in users}
    try:
        for record in iter_turns_for_users(paths, users, days=days, limit=limit):
            uid = str(record["session"])
            user_text = str(record.get("user") or "")
            if gate and not worth_extracting(user_text):
                continue
            try:
                timestamp = float(record.get("t") or 0)
            except (TypeError, ValueError):
                timestamp = 0
            observed_at = datetime.fromtimestamp(timestamp) if timestamp > 0 else datetime.now()
            scope = f"{uid}:{int(timestamp // (6 * 3600)) if timestamp else stats[uid]['turns']}"
            before = len(event_memory._load_events(uid))
            try:
                items = await extract_and_ingest(
                    client=client, model=model, store=store, user_id=uid,
                    user_text=user_text, assistant_text=str(record.get("reply") or ""),
                    session_id=scope, observed_at=observed_at, zhipu_client=zhipu,
                )
            except Exception as exc:
                print(f"[update] {uid} 一轮失败（跳过）: {exc!r}")
                continue
            after = len(event_memory._load_events(uid))
            stats[uid]["turns"] += 1
            stats[uid]["accepted"] += len(items)
            stats[uid]["events"] += max(0, after - before)
            total = sum(s["turns"] for s in stats.values())
            if total % 100 == 0:
                print(f"[update] 已处理 {total} 轮…", flush=True)
    finally:
        await client.close()
        if zhipu is not None:
            await zhipu.close()
    return {"days": days, "users": stats,
            "total_turns": sum(s["turns"] for s in stats.values()),
            "total_accepted": sum(s["accepted"] for s in stats.values()),
            "total_events": sum(s["events"] for s in stats.values())}


def run_update(args) -> None:
    paths = _resolve_inputs(args.input)
    report = asyncio.run(refresh_users(
        paths=paths, users=args.user, days=args.days,
        limit=args.limit, gate=not args.no_gate,
    ))
    print(json.dumps(report, ensure_ascii=False, indent=2))


# ==================== 把 v1 卡的 significant_moments 并进 v2 ====================

def migrate_v1_moments(*, v1_dir: Path, dry_run: bool = False, store=None) -> dict:
    """把 v1 卡的 `significant_moments` 并进 v2 库（作为 `fact`，`temporal_scope=past`）。

    **只搬这一类**，因为它是"她经历过的事"——属于"**说什么**"那类信息（用户会问起），
    和"**怎么说**"的性格不同；后者已实验证明注入了也测不出差异（见 `评测与实验.md` 附录）。

    `user_facts` / `impressions` **不搬**：前者 V2 会从真实对话自己抽，后者按实验结论不做。

    ⚠️ 这些条目**没有对话证据**（v1 卡只存了 date + summary），所以证据里**如实写
    "V1 卡迁移"**，不伪造一段不存在的对话摘录。设计文档 §五 说过"别机械搬 v1"——
    这里的例外只限 moments，理由是它跟 `user_facts` 的性质不同。
    """
    import nonebot

    try:
        nonebot.get_driver()
    except ValueError:
        nonebot.init()

    from src.plugins.chatbot.memory_v2 import ShadowMemoryStore

    store = store or ShadowMemoryStore()
    users = 0
    migrated = 0
    for path in sorted(Path(v1_dir).glob("*.json")):
        try:
            card = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(card, dict):
            continue
        pending = []
        for moment in card.get("significant_moments") or []:
            summary = moment.get("summary") if isinstance(moment, dict) else moment
            date = (moment.get("date") if isinstance(moment, dict) else "") or ""
            if summary and str(summary).strip():
                pending.append((str(summary).strip(), str(date)))
        if not pending:
            continue
        users += 1
        for summary, date in pending:
            if dry_run:
                migrated += 1
                continue
            store.ingest(
                path.stem,
                [{
                    "kind": "fact",
                    "key": "moment",
                    "value": summary,
                    "action": "upsert",
                    "temporal_scope": "past",
                    "valid_for": "none",
                    "explicit": True,
                    "confidence": 0.9,
                }],
                source={
                    "session_id": f"v1-migrate:{path.stem}",
                    "observed_at": datetime.now().isoformat(),
                    "user_text": f"（V1 记忆卡迁移，原文日期 {date or '未记'}）",
                    "assistant_text": "",
                },
            )
            migrated += 1
    return {"users": users, "moments": migrated, "dry_run": dry_run}


def run_migrate_moments(args) -> None:
    report = migrate_v1_moments(v1_dir=Path(args.v1_dir), dry_run=bool(args.dry_run))
    print(json.dumps(report, ensure_ascii=False, indent=2))


# ==================== 合并"单值 key 攒了多份" ====================

def dedupe_single_valued(*, dry_run: bool = False) -> dict:
    """把库里**同一个单值 key 攒了多份**的合并成一份（保留最新那条）。

    为什么要它：顶替规则以前只认 `temporal_scope == "current"`，而模型常把
    `preferred_name` 标成 `timeless` → 走"累积" → 同一个名字存 3 份、**每轮注入 3 次**
    （实测 900000001）。规则已修（`_SINGLE_VALUED_FACT_KEYS` 无条件顶替），
    但**已经攒下的存量**不会自己消失，所以补这一趟。

    做法：把最新那条**重新 ingest 一次**——修好的顶替规则会把同键的旧份标记为 superseded。
    """
    import nonebot

    try:
        nonebot.get_driver()
    except ValueError:
        nonebot.init()

    from src.plugins.chatbot.memory_v2 import ShadowMemoryStore, _SINGLE_VALUED_FACT_KEYS

    store = ShadowMemoryStore()
    # ⚠️ 不能靠"重新 ingest 最新那条"来触发顶替：同一条证据（同 session+摘录+时间）会被
    #    ingest 判成 `duplicate_evidence` **在顶替那步之前就 continue 了**（试过，静默无效）。
    #    所以直接改库状态：同 key 只留最新，其余标 superseded。
    now = datetime.now().isoformat()
    with store._lock:
        state = store._load()
        changed = 0
        for user in (state.get("users") or {}).values():
            groups: dict[str, list[dict]] = {}
            for memory in user.get("memories") or []:
                if (memory.get("kind") == "fact"
                        and memory.get("status") in {"confirmed", "active"}
                        and memory.get("key") in _SINGLE_VALUED_FACT_KEYS):
                    groups.setdefault(memory["key"], []).append(memory)
            for memories in groups.values():
                if len(memories) < 2:
                    continue
                newest = max(memories, key=lambda m: str(m.get("last_observed_at") or ""))
                for memory in memories:
                    if memory is not newest:
                        memory["status"] = "superseded"
                        memory["invalidated_at"] = now
                        changed += 1
        if not dry_run and changed:
            store._save(state)
    return {"collapsed": changed, "dry_run": dry_run}


def run_dedupe_single_valued(args) -> None:
    print(json.dumps(dedupe_single_valued(dry_run=bool(args.dry_run)),
                     ensure_ascii=False, indent=2))


__all__ = [
    "redact_user_id",
    "load_state",
    "build_audit_report",
    "positive_limit",
    "iter_private_turns",
    "density_gate",
    "run_audit",
    "run_replay",
    "replay",
    "run_rebuild",
    "rebuild",
    "run_migrate_moments",
    "migrate_v1_moments",
    "run_dedupe_single_valued",
    "dedupe_single_valued",
]
