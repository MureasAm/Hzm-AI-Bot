"""本地记忆与日志的文件操作。路径、锁和写入失败的处理由各存储决定。"""
import json
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any


def session_file(directory: Path, session: str, suffix: str = ".json") -> Path:
    """短期记忆、会话记忆和聊天记录共用同一套文件名。"""
    name = re.sub(r"[^\w.-]", "_", str(session))
    return directory / f"{name}{suffix}"


def read_json(path: Path, default=None, *, strip: bool = False) -> Any:
    """缺失、读失败或非法 JSON 返回默认值，合法内容的形状由调用方校验。"""
    try:
        text = path.read_text(encoding="utf-8")
        return json.loads(text.strip() if strip else text)
    except (OSError, json.JSONDecodeError):
        return default


def read_session(path: Path) -> Any:
    """旧会话文件允许 JSON 外带有额外的空白字符。"""
    return read_json(path, strip=True) if path.exists() else None


def write_json(path: Path, data: Any, *, indent: int, temp_suffix: str | None = None) -> None:
    """同目录写临时文件再替换，避免并发读到半份 JSON。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(temp_suffix or path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=indent), encoding="utf-8")
    os.replace(tmp, path)


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def archive_legacy_file(path: Path) -> Path:
    """迁移完成后保留原件。旧归档已存在时追加时间戳，避免 Windows 重名失败。"""
    target = path.with_suffix(path.suffix + ".migrated")
    if target.exists():
        target = target.with_name(f"{target.name}.{int(time.time())}")
    path.rename(target)
    return target


def split_sessions(legacy: Path, directory: Path, record_type: type,
                   write: Callable[[Path, Any], None], label: str) -> None:
    """只补尚未拆出的会话。所有写入成功后才归档，失败时由调用方回读旧文件。"""
    data = read_session(legacy)
    if not isinstance(data, dict):
        return
    count = 0
    for uid, value in data.items():
        # 最早的短期记忆允许整个历史只存一行字符串。
        if record_type is list and isinstance(value, str):
            value = [value] if value.strip() else []
        if not isinstance(value, record_type) or not value:
            continue
        path = session_file(directory, uid)
        if not path.exists():
            write(path, value)
            count += 1
    archived = archive_legacy_file(legacy)
    print(f"[{label}] 旧单文件已拆分：{count} 个会话 → {directory}（原件存为 {archived.name}）")


def load_sessions(directory: Path, record_type: type) -> dict:
    """仅供调试和离线检查，运行时按会话读取。"""
    return {
        path.stem: value
        for path in directory.glob("*.json")
        if (value := read_session(path)) and isinstance(value, record_type)
    }
