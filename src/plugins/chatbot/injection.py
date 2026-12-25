"""V14 注入模板加载与渲染。

主目录按正常主回复的首次出现位置排列；旧数据路径保持稳定。
状态和理解下的子目录是动态段复用/兼容片段。order 仅用于目录清单；
实际 messages 顺序由 core.build_message_list 与 handle_chat 决定。
文案仍按稳定 block id + key 加载，不依赖目录名或序号。
"""
import json

from .constants import INJECTION_DIR, BLOCK_FILE, SYSTEM_PROMPT_FILE

_blocks_cache: dict | None = None
_raw_cache: dict = {}


def load_blocks() -> dict:
    """扫描 `persona/injection/`，返回 {id: block}；加载主块及一层子片段。

    文件坏掉/缺 `id` 的块会被跳过而不是抛异常——**注入链不能因为一个块写坏了就整条挂掉**。
    真正的检查交给 `tests/test_injection.py`，那里会红。
    """
    global _blocks_cache
    if _blocks_cache is not None:
        return _blocks_cache
    blocks: dict = {}
    if INJECTION_DIR.exists():
        for p in sorted((*INJECTION_DIR.glob(f"*/{BLOCK_FILE}"),
                         *INJECTION_DIR.glob(f"*/*/{BLOCK_FILE}"))):
            d = p.parent
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, dict) and data.get("id"):
                data.setdefault("dir", d.relative_to(INJECTION_DIR).as_posix())
                blocks[data["id"]] = data
    _blocks_cache = blocks
    return blocks


def block(block_id: str) -> dict:
    """取一个块的元数据；没有就抛——**打错块名要立刻炸**，不要静默注个空的。"""
    blocks = load_blocks()
    if block_id not in blocks:
        raise KeyError(f"没有这个注入块：{block_id}（现有：{', '.join(blocks)}）")
    return blocks[block_id]


def order() -> list:
    """按目录展示顺序返回块 id（实际消息由 core 组装）。"""
    return sorted(load_blocks(), key=lambda k: load_blocks()[k].get("order", 999))


def T(block_id: str, key: str = "main", **kwargs) -> str:
    """渲染一个块的文案模板。`key` 是 `strings` 里的名字（单条模板的块用默认的 "main"）。

    占位符用 `str.format` 的风格（`{weekly}`）。**缺参数会直接 KeyError**，
    这是故意的：宁可炸在测试里，也不要注一句缺了半截的话给她。
    """
    b = block(block_id)
    strings = b.get("strings") or {}
    if key not in strings:
        raise KeyError(f"块 {block_id} 里没有字符串 {key}（现有：{', '.join(strings)}）")
    return strings[key].format(**kwargs)


def raw(block_id: str) -> str:
    """`kind=raw_file` 的块：整块内容就是那个文件（目前只有骨架）。"""
    b = block(block_id)
    if b.get("kind") != "raw_file":
        raise TypeError(f"块 {block_id} 不是 raw_file，用 T() 取它的文案")
    if block_id not in _raw_cache:
        p = (INJECTION_DIR / b["dir"] / b["source"]).resolve()
        _raw_cache[block_id] = p.read_text(encoding="utf-8")
    return _raw_cache[block_id]


def behavior_sentence(key: str, value: str) -> str:
    """第 3 块（相处方式）的「键 → 行为句」查表；没有对应句子返回空串。

    键形如 `("support_style", "comfort")`，在 block.json 里写成 `support_style.comfort`。
    """
    table = (block("profile").get("strings") or {}).get("behaviors") or {}
    return table.get(f"{key}.{value}", "")


def weekly_row(x: dict) -> str:
    """周表一行 → 注入文本。`周一 18:00（唱歌）`。

    `time` **不归一**：图上写"动态通知"就原样进来——换成"无固定时间"等于把
    "还没定、看动态"这条信息扔掉（2026-10-16 用户提的，旧版识图脚本就是这么丢的）。
    """
    head = f"{x.get('day', '')} {x.get('time', '')}".strip()
    extra = [str(x.get(k) or "").strip() for k in ("topic", "note")]
    extra = [e for e in extra if e]
    return f"{head}（{'／'.join(extra)}）" if extra else head


def format_weekly(weekly: list) -> str:
    """周表整体 → 一行注入文本。"""
    return "、".join(weekly_row(x) for x in weekly if x.get("day"))


def system_prompt() -> str:
    """骨架全文（第 1 块）。`core.py` 启动时读的就是它。"""
    return SYSTEM_PROMPT_FILE.read_text(encoding="utf-8")


def overview() -> str:
    """列出主模板和复用/兼容片段及实际位置。"""
    lines = ["展示序  路径  块名  何时注入 / 实际位置", "-" * 68]
    for bid in order():
        b = load_blocks()[bid]
        lines.append(f"{b.get('order', '?'):>3}  {b['dir']}  {b.get('title', bid)}  {b.get('when', '')}")
        if b.get("placement"):
            lines.append("     " + b["placement"])
    return "\n".join(lines)


__all__ = ["load_blocks", "block", "order", "T", "raw", "behavior_sentence",
           "weekly_row", "format_weekly", "system_prompt", "overview"]