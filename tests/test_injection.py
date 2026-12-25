# -*- coding: utf-8 -*-
"""注入层（persona/injection/ + injection.py）的结构测试。

为什么值得单独测：这一层是 2026-10-16 从四个 py 文件里抽出来的，**抽的时候靠
「输出逐字不变」验证过一次**（scripts/injection_snapshot.py 抓的快照）。
那之后没有任何东西拦着它再次漂移——改错一个块名、漏一个占位符、
把两个块的序号写重，都只会在某次真聊天里静默少注一段。所以这里把它钉住。
"""
import re
import string
from pathlib import Path

import pytest

from src.plugins.chatbot import injection as inj

EXPECTED_IDS = [
    "identity", "scene", "schedule", "state", "profile", "preferences", "core_stories",
    "group", "query_hint", "terms", "behaviors", "corpus", "events", "history",
    "now", "commitment", "actions", "selfref",
    "session", "prev_session", "same_request", "mood", "daily", "batch",
]


# ---------------------------------------------------------------- 目录结构

def test_all_24_blocks_load():
    blocks = inj.load_blocks()
    assert sorted(blocks) == sorted(EXPECTED_IDS), "块的 id 集合变了"


def test_order_is_0_to_23_and_unique():
    orders = [inj.load_blocks()[b]["order"] for b in EXPECTED_IDS]
    assert sorted(orders) == list(range(0, 24)), "序号必须 0..23 且不重复"


def test_main_template_folders_follow_display_order_and_fragments_are_owned():
    main = [bid for bid in inj.order() if "/" not in inj.block(bid)["dir"]]
    assert main == EXPECTED_IDS[:18]
    paths = [inj.block(bid)["dir"] for bid in main]
    assert paths == sorted(paths)
    for bid in EXPECTED_IDS[18:]:
        expected = "06_understanding" if bid == "batch" else "03_0_state"
        assert inj.block(bid)["dir"] == f"{expected}/{bid}"
    actual = list(inj.INJECTION_DIR.glob("*/block.json")) + list(inj.INJECTION_DIR.glob("*/*/block.json"))
    assert len(actual) == len(EXPECTED_IDS)


def test_order_function_follows_display_order():
    assert inj.order() == EXPECTED_IDS


# ---------------------------------------------------------------- 每个块的必备字段

@pytest.mark.parametrize("bid", EXPECTED_IDS)
def test_block_has_required_metadata(bid):
    b = inj.block(bid)
    for field in ("id", "order", "title", "when", "source", "_readme"):
        assert b.get(field) not in (None, ""), f"{bid} 缺字段 {field}"
    assert len(b["_readme"]) > 40, f"{bid} 的 _readme 太短，等于没写"


@pytest.mark.parametrize("bid", EXPECTED_IDS)
def test_block_is_either_strings_or_raw_file(bid):
    b = inj.block(bid)
    if b.get("kind") == "raw_file":
        assert b.get("source"), f"{bid} 是 raw_file 但没有 source"
        return
    strings = b.get("strings")
    assert isinstance(strings, dict) and strings, f"{bid} 既不是 raw_file 也没有 strings"


# ---------------------------------------------------------------- 模板能不能渲染

def _placeholders(tpl: str) -> set:
    return {name for _, name, _, _ in string.Formatter().parse(tpl) if name}


@pytest.mark.parametrize("bid", EXPECTED_IDS)
def test_every_template_renders(bid):
    """占位符都能用假参数填上——**缺参数会在真聊天里 KeyError**，在这里先炸。"""
    b = inj.block(bid)
    if b.get("kind") == "raw_file":
        pytest.skip("raw_file 不套模板")
    for key, tpl in (b.get("strings") or {}).items():
        if key == "behaviors":
            continue          # 那是张表，不是模板
        dummy = {name: "X" for name in _placeholders(tpl)}
        out = tpl.format(**dummy)
        assert out and "{" not in out, f"{bid}.{key} 渲染后还留着花括号"


def test_no_block_template_has_stray_brace():
    """模板里不该有字面的花括号——format 会把它当占位符。"""
    for bid in EXPECTED_IDS:
        b = inj.block(bid)
        for key, tpl in (b.get("strings") or {}).items():
            if key == "behaviors":
                continue
            # 合法占位符之外的 { 或 }
            stripped = re.sub(r"\{\w+\}", "", tpl)
            assert "{" not in stripped and "}" not in stripped, f"{bid}.{key} 有裸花括号"


# ---------------------------------------------------------------- 段头与命名

def test_each_text_block_starts_with_its_header():
    """除了 raw_file，每块的第一句都该是【段头】——出问题时一眼能认出是哪块注的。"""
    for bid in EXPECTED_IDS:
        b = inj.block(bid)
        if b.get("kind") == "raw_file":
            continue
        if bid == "selfref":
            # 自称那句是**收尾的一句弱约束**（policy=guard），不是内容块：
            # 实验用的原句就是不带段头的“回复时，需要自称就用…”，加【】会改掉被测文本。
            continue
        for key, tpl in (b.get("strings") or {}).items():
            if key in ("behaviors", "item", "contradiction", "fallback", "tail", "line",
                       "private", "group",
                       # 关联背景的关系句是拼进"段头"里的碎片
                       "associations_written_by", "associations_representative",
                       "associations_located_in"):
                # private/group 是 01_scene 的场景文案（用户逐字给定，不带段头）
                continue       # 拼接用的碎片，不带头
            assert tpl.startswith("【"), f"{bid}.{key} 没有以段头开头：{tpl[:20]}"


def test_labels_mentioned_in_block_text_are_real():
    """块文案里提到的【X】必须是真存在的段头——历史上骨架写过【行为指令】而代码叫
    【当前情境下的行为指令】，两边谁也不知道对方改了名。"""
    known = set()
    for bid in EXPECTED_IDS:
        b = inj.block(bid)
        if b.get("kind") == "raw_file":
            continue
        for tpl in (b.get("strings") or {}).values():
            if isinstance(tpl, str):
                known.update(re.findall(r"【([^】]{1,12})】", tpl))
    for bid in EXPECTED_IDS:
        b = inj.block(bid)
        for key, tpl in (b.get("strings") or {}).items():
            if not isinstance(tpl, str):
                continue
            if tpl.startswith("【"):        # 段头本身当然要算
                continue
            for ref in re.findall(r"【([^】]{1,12})】", tpl):
                assert ref in known, f"{bid}.{key} 提了个不存在的段头【{ref}】"


# ---------------------------------------------------------------- 周表那行

def test_weekly_row_keeps_the_original_wording():
    """`time` **不归一**——图上写「动态通知」就是「动态通知」。

    旧识图脚本把「没有固定时间」和「动态通知」都写成「无固定时间」，等于把
    「还没定、看动态」这条信息扔掉，模型只会当成「这天不播」（2026-10-16 用户提的）。
    """
    assert inj.weekly_row({"day": "周二", "time": "动态通知"}) == "周二 动态通知"
    assert inj.weekly_row({"day": "周三", "time": "待定"}) == "周三 待定"


def test_weekly_row_appends_topic_then_note():
    assert inj.weekly_row({"day": "周一", "time": "18:00", "topic": "唱歌"}) == "周一 18:00（唱歌）"
    assert inj.weekly_row({"day": "周五", "time": "20:00", "topic": "游戏",
                           "note": "联动"}) == "周五 20:00（游戏／联动）"
    assert inj.weekly_row({"day": "周六", "time": "19:00", "topic": "", "note": ""}) == "周六 19:00"


def test_format_weekly_joins_rows():
    out = inj.format_weekly([
        {"day": "周一", "time": "18:00", "topic": "唱歌"},
        {"day": "周二", "time": "动态通知"},
    ])
    assert out == "周一 18:00（唱歌）、周二 动态通知"


def test_format_weekly_skips_rows_without_day():
    assert inj.format_weekly([{"time": "18:00"}, {"day": "周一", "time": "18:00"}]) == "周一 18:00"


# ---------------------------------------------------------------- 骨架与行为句表

def test_system_prompt_is_readable():
    text = inj.system_prompt()
    assert text.startswith("# 灰泽满")
    assert len(text) > 1500


def test_behavior_sentence_table_covers_the_13_used_keys():
    """相处方式那张表必须覆盖 memory_v2 会产出的键，缺一个就静默少一句。"""
    assert inj.behavior_sentence("support_style", "comfort")
    assert inj.behavior_sentence("self_reference", "nickname") == ""
    assert inj.behavior_sentence("不存在的键", "x") == ""


# ---------------------------------------------------------------- 数据文件都还在

DATA_FILES = [
    ("02_schedule", "schedule.json"),
    ("04_preferences", "preferences.json"),
    ("05_core_stories", "core_stories.json"),
    ("05_core_stories", "core_story_vectors.json"),
    ("07_terms", "terms.json"),
    ("07_terms", "associations.json"),
    ("10_behaviors", "behaviors.json"),
    ("10_behaviors", "behavior_keywords.json"),
    ("11_corpus", "statement_final.json"),
    ("11_corpus", "corpus_vectors.json"),
    ("11_corpus", "corpus_keywords.json"),
    ("11_corpus", "corpus_asks.json"),
]


@pytest.mark.parametrize("folder,filename", DATA_FILES)
def test_data_file_lives_in_its_block_folder(folder, filename):
    p = Path(inj.INJECTION_DIR) / folder / filename
    assert p.exists(), f"{p} 不见了——数据必须跟着它服务的块走"


def test_old_folders_are_gone():
    """旧位置必须真的空掉，不然「一份数据两个家」迟早打架。"""
    persona = Path(inj.INJECTION_DIR).parent
    assert not (persona / "behavior").exists(), "persona/behavior/ 该空了"
    assert not (persona / "world").exists(), "persona/world/ 该整个删掉（数据进了 injection/，legendary 进了 decision/）"
    assert not (persona / "media").exists(), "persona/media/ 该整个删掉（stickers 进了 decision/）"
    assert {d.name for d in persona.iterdir() if d.is_dir()} == {"core", "injection", "decision"}

def test_group_block_allows_occasional_chime_in():
    """群聊文案不能写成“只有点名才是在跟她说话”（2026-10-20）。

    接话门允许她对没点名的情绪批次偶尔插一句；文案若写“只有点名才算跟她说话”，
    模型被允许发言时会回「没点我，才不管」或「（不说话，潜水）」。

    2026-10-23 之后还要求：`address_note` 只保留**正向**文案（“有人在跟你说话”），
    不再有“本批无人点名”那种把“没被点名”喂给模型的句子。
    """
    t = inj.T("group", context="在场成员：甲")
    assert "也可以顺着话题接一句" in t
    assert "只有点名或 @ 灰泽满时才是在跟她说话" not in t
    note = inj.T("group", "address_note", note="乙说「你怎么看」")
    assert "有人在跟你说话" in note and "内部信息" in note
    assert "无人点名" not in note


def test_group_thread_note_renders():
    t = inj.T("group", "thread_note", note="甲在说天气，乙接了一句。")
    assert t.startswith("【群聊对话线】")
    assert "甲在说天气" in t


def test_name_budget_renders():
    t = inj.T("profile", "name_budget", name="温温", n=3)
    assert "温温" in t and "3 次" in t
    assert "尽量别再叫" in t

def test_v14_understanding_and_dynamic_state_keep_runtime_order(monkeypatch):
    """目录整理只改模板位置，不能改变真正 messages 的语义顺序。"""
    from src.plugins.chatbot import core
    monkeypatch.setattr(core, "load_schedule", lambda: {"weekly": [{"day": "周一", "time": "待定"}]})
    monkeypatch.setattr(core, "sticker_group_names", lambda: set())
    trace = {}
    messages = core.build_message_list(
        "测试原话", [], [],
        state_stable="测试稳定卡", understanding_card="测试 U 理解",
        event_context="测试事件", history_turns=[
            {"role": "user", "content": "测试历史"},
            {"role": "assistant", "content": "测试回复"},
        ],
        state_dynamic="测试动态状态", reminders_context="测试提醒",
        show_actions=True, prefetch_context="测试预取", recall_context="测试回查",
        video_context="测试视频", trace=trace,
    )
    expected = ["schedule", "state_stable", "understanding", "events", "history",
                "state_dynamic", "reminders", "actions", "prefetch", "reply_evidence",
                "video_info", "selfref"]
    assert [k for k in trace["blocks"] if k in expected] == expected
    assert messages[-1] == {"role": "user", "content": "测试原话"}
    assert any(m["role"] == "assistant" and m["content"] == "测试回复" for m in messages)
