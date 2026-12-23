import hashlib
import json
import os
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from src.plugins.chatbot import material_retrieval as materials
from src.plugins.chatbot import retrieval
from src.plugins.chatbot.retrieval_context import RetrievalContext


class PreferenceSelector:
    def __init__(self, choose):
        self.choose = choose
        self.requests = []
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kwargs):
        payload = json.loads(kwargs["messages"][-1]["content"])
        rows = payload["候选材料"]
        self.requests.append(rows)
        result = {"keep": [row["编号"] for row in rows if self.choose(row)]}
        message = SimpleNamespace(content=json.dumps(result))
        return SimpleNamespace(choices=[SimpleNamespace(message=message)], usage=None)


def conversation(query):
    return RetrievalContext(query, response_task=query, response_scope="conversation",
                            needs=("preference",), asks_personal_choice=True)


@pytest.fixture
def index_files(tmp_path, monkeypatch):
    vectors = {"author2": [1, 0], "author": [9, 1], "food": [7, 4], "soda": [5, 4],
               "fruit": [-1, 0], "singer": [-4, 8], "phone": [0, 1], "sports": [-1, 2]}
    entries = [v for v in retrieval.load_preferences() if v["id"] in vectors]
    source_path = tmp_path / "preferences.json"
    source_path.write_text(json.dumps({"entries": entries}, ensure_ascii=False), encoding="utf8")
    monkeypatch.setattr(retrieval, "PREFERENCES_FILE", source_path)
    monkeypatch.setattr(retrieval, "_preferences_cache", None)
    rows = {}
    for entry in entries:
        text = f"分类：{entry['category']}\n关键词：{'、'.join(entry['keywords'])}\n事实：{entry['text']}"
        rows[entry["id"]] = {"digest": hashlib.sha256(text.encode()).hexdigest(), "vector": vectors[entry["id"]]}
    index = {"model": "embedding-3", "dim": 2, "rows": rows}
    path = tmp_path / "vectors.json"
    path.write_text(json.dumps(index), encoding="utf8")
    monkeypatch.setattr(materials, "PREFERENCE_VECTOR_FILE", path, raising=False)
    return source_path, path, index


async def test_paraphrase_offers_ranked_four_but_only_approved_evidence_reaches_reply(index_files):
    query = "小满，你最馋哪道菜？"
    client = PreferenceSelector(lambda row: row["属性"]["category"] == "食物")
    result = await materials.retrieve_contextual_materials(conversation(query), [1, 0], client)
    trace = result["selection_trace"]["preference_candidates"]
    assert trace["direct"] == []
    assert trace["catalog"] == ["author2", "author", "food", "soda"]
    only_request, = client.requests
    assert len(only_request) == len(trace["catalog"])
    foods = next(row for row in only_request if row["属性"]["category"] == "食物")
    approved, = result["preference_items"]
    assert approved["id"] == "food"
    assert foods["内容"] == approved["text"]
    assert "椰子鸡" in approved["text"] and "不爱吃土豆" in approved["text"]
    assert [use.item_id for use in result["material_uses"]] == ["food"]


async def test_alias_and_lexical_hits_stay_first_and_are_not_duplicated(index_files):
    query = "周董最爱吃什么？"
    client = PreferenceSelector(lambda row: False)
    result = await materials.retrieve_contextual_materials(conversation(query), [1, 0], client)
    trace = result["selection_trace"]["preference_candidates"]
    assert trace["direct"][:2] == ["singer", "food"]
    assert trace["catalog"] == ["author2", "author"]
    assert not set(trace["direct"]).intersection(trace["catalog"])
    assert not result["preference_items"]
    assert [row["属性"]["category"] for row in client.requests[0][:2]] == ["喜欢的歌手", "食物"]


async def test_two_author_rows_have_distinct_evidence_and_cap_shared_with_direct_hits(index_files):
    client = PreferenceSelector(lambda row: True)
    result = await materials.retrieve_contextual_materials(conversation("你喜欢哪位写故事的人？"), [1, 0], client)
    authors = [r["内容"] for r in client.requests[0] if r["属性"]["category"] == "作家"]
    assert len(authors) == 2 and "安房直子" in authors[0] and "很尊敬" in authors[1]
    assert [p["id"] for p in result["preference_items"]] == ["author2", "author"]


@pytest.mark.parametrize("query,expected_direct,expected_catalog", [
    ("土豆、芒果、汽水", ["food", "fruit", "soda"], ["author2"]),
    ("土豆、芒果、汽水、电话和跑步", ["food", "fruit", "soda", "phone", "sports"], []),
])
async def test_explicit_preferences_stay_in_order_even_beyond_the_nomination_budget(
        index_files, query, expected_direct, expected_catalog):
    client = PreferenceSelector(lambda row: row["属性"]["category"] in ("饮料", "运动"))
    result = await materials.retrieve_contextual_materials(conversation(query), [1, 0], client)
    trace = result["selection_trace"]["preference_candidates"]
    assert trace["direct"] == expected_direct and trace["catalog"] == expected_catalog
    expected_kept = ["soda", "sports"] if "sports" in expected_direct else ["soda"]
    assert [p["id"] for p in result["preference_items"]] == expected_kept


@pytest.mark.parametrize("fault", ["no_query_vector", "wrong_model", "missing", "corrupt", "wrong_dim", "zero_query"])
async def test_unusable_vectors_leave_direct_hits_eligible_without_catalog(index_files, fault):
    _, path, index = index_files
    vector = [1, 0]
    if fault == "missing":
        path.unlink()
    elif fault == "corrupt":
        path.write_text("{", encoding="utf8")
    elif fault == "no_query_vector":
        vector = None
    elif fault == "zero_query":
        vector = [0, 0]
    else:
        index["model" if fault == "wrong_model" else "dim"] = "another-model" if fault == "wrong_model" else 3
        path.write_text(json.dumps(index), encoding="utf8")
    result = await materials.retrieve_contextual_materials(conversation("土豆"), vector,
                                                            PreferenceSelector(lambda row: True))
    trace = result["selection_trace"]["preference_candidates"]
    assert trace["direct"] == ["food"] and trace["catalog"] == []
    assert [p["id"] for p in result["preference_items"]] == ["food"]


@pytest.mark.parametrize("mutation", ["text", "keywords", "category", "row_dimension"])
async def test_only_the_changed_or_invalid_card_is_omitted_from_semantic_search(index_files, mutation, monkeypatch):
    source_path, path, index = index_files
    source = json.loads(source_path.read_text(encoding="utf8"))
    row = next(e for e in source["entries"] if e["id"] == "author2")
    if mutation == "row_dimension":
        index["rows"]["author2"]["vector"] = [1, 0, 0]
        path.write_text(json.dumps(index), encoding="utf8")
    else:
        if mutation == "keywords":
            row["keywords"].append("新增别名")
        else:
            row[mutation] += "（已更新）"
        source_path.write_text(json.dumps(source, ensure_ascii=False), encoding="utf8")
        monkeypatch.setattr(retrieval, "_preferences_cache", None)
    result = await materials.retrieve_contextual_materials(conversation("这几位你更中意谁"), [1, 0],
                                                            PreferenceSelector(lambda r: True))
    trace = result["selection_trace"]["preference_candidates"]
    assert trace["direct"] == []
    assert trace["catalog"] == ["author", "food", "soda", "phone"]
    # An exact literal still uses the current source card even when its embedding is stale.
    exact = await materials.retrieve_contextual_materials(conversation("安房直子"), [1, 0],
                                                          PreferenceSelector(lambda r: r["内容"] == row["text"]))
    assert "author2" in exact["selection_trace"]["preference_candidates"]["direct"]
    assert row["text"] in [p["text"] for p in exact["preference_items"]]


async def test_atomic_replacement_changes_selection_without_a_process_restart(index_files):
    _, path, index = index_files
    query = conversation("你更中意哪一种？")
    client = PreferenceSelector(lambda r: True)
    first = await materials.retrieve_contextual_materials(query, [1, 0], client)
    assert first["selection_trace"]["preference_candidates"]["catalog"][0] == "author2"
    index["rows"]["fruit"]["vector"], index["rows"]["author2"]["vector"] = [1, 0], [-1, 0]
    replacement = path.with_suffix(".tmp")
    replacement.write_text(json.dumps(index), encoding="utf8")
    old_time = path.stat().st_mtime_ns
    os.utime(replacement, ns=(old_time, old_time + 2_000_000_000))
    replacement.replace(path)
    second = await materials.retrieve_contextual_materials(query, [1, 0], client)
    assert second["selection_trace"]["preference_candidates"]["catalog"][0] == "fruit"


@pytest.mark.parametrize("changes", [
    {"response_scope": "general_task"}, {"response_task": ""}, {"needs": ()}, {"is_user_msg": False},
    {"asks_personal_choice": False},
])
async def test_catalog_needs_a_user_conversation_task_and_enabled_preference_source(changes, index_files):
    context = replace(conversation("小满，你最馋哪道菜？"), **changes)
    client = PreferenceSelector(lambda row: True)
    result = await materials.retrieve_contextual_materials(context, [1, 0], client)
    assert result["selection_trace"]["preference_candidates"]["catalog"] == []
    assert not client.requests
    assert not result["preference_items"]


async def test_unavailable_shared_selector_rejects_direct_and_catalog_candidates(index_files):
    result = await materials.retrieve_contextual_materials(conversation("你爱吃什么？"), [1, 0], None)
    assert result["selection_trace"]["preference_candidates"]["direct"] == ["food"]
    assert not result["selection_trace"]["batches"]["materials"]
    assert result["preference_items"] == []


async def test_unknown_personal_choice_keeps_direct_terms_and_graph_preference_candidates():
    raw = RetrievalContext("周董最爱吃什么？", response_task="询问第三人的选择",
                           response_scope="conversation", needs=("preference",))
    result = await materials.retrieve_contextual_materials(raw, None, PreferenceSelector(lambda row: False))
    trace = result["selection_trace"]["preference_candidates"]
    assert trace["direct"][:2] == ["singer", "food"] and trace["catalog"] == []


async def test_normal_retrieval_carries_the_same_l3_choice_to_the_catalog(monkeypatch, index_files):
    from src.plugins.chatbot import core
    from src.plugins.chatbot.turn_understanding import TurnFocus, TurnUnderstanding

    query = "这杯你来替我选吧"
    understanding = TurnUnderstanding(TurnFocus.SHARED, "请角色替用户选", "挑一杯喝的", (), (), ())
    monkeypatch.setattr(core, "classify_l3", AsyncMock(return_value={
        "behavior": "", "classification_ok": True, "needs_ok": True, "needs": ["preference"],
        "task": "挑一杯喝的", "scope": "conversation", "understanding": understanding,
        "asks_personal_choice": True}))
    embed = AsyncMock(return_value=[1, 0])
    monkeypatch.setattr(core, "embed_query", embed)
    monkeypatch.setattr(core, "aux_clients_or", lambda _: (PreferenceSelector(lambda row: False), None))
    got = await core.gather_retrieval(query, query, "", None, None, context=RetrievalContext(query))
    assert got["context"].understanding is understanding
    assert got["selection_trace"]["preference_candidates"]["catalog"] == ["author2", "author", "food", "soda"]
    embed.assert_awaited_once()
