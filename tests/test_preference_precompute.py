import asyncio
import hashlib
import importlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def builder(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    return importlib.import_module("precompute_preferences")


def entry(item_id, fact):
    return {"id": item_id, "category": "口味", "keywords": ["甜", "酸"], "text": fact}


def source(path, *entries):
    path.write_text(json.dumps({"entries": entries}, ensure_ascii=False), encoding="utf-8")


def fake_client(builder, monkeypatch):
    client = MagicMock()
    client.__aenter__.return_value = client
    vector = [0.1] * 2048
    client.embeddings.create = AsyncMock(return_value=SimpleNamespace(
        data=[SimpleNamespace(embedding=vector)], model="embedding-3"))
    monkeypatch.setattr(builder, "_embedding_client", lambda: client)
    return client.embeddings.create


def test_incremental_by_id_and_exact_embedding_input(tmp_path, builder, monkeypatch):
    src, out = tmp_path / "prefs.json", tmp_path / "vectors.json"
    embed = fake_client(builder, monkeypatch)
    a, b, c = entry("a", "爱甜"), entry("b", "吃酸"), entry("c", "陈皮")
    source(src, a, b, c)
    asyncio.run(builder.run(src, out))
    data = json.loads(out.read_bytes())
    text = "分类：口味\n关键词：甜、酸\n事实：爱甜"
    assert data["model"] == "embedding-3" and data["dim"] == 2048
    assert data["rows"]["a"] == {
        "digest": hashlib.sha256(text.encode("utf-8")).hexdigest(), "vector": [0.1] * 2048}
    assert embed.await_args_list[0].kwargs == {"input": text, "model": "embedding-3"}

    embed.reset_mock()
    source(src, dict(a, pattern="甜食"), dict(b, keywords=["柠檬"]), entry("d", "陈皮"))
    asyncio.run(builder.run(src, out))
    assert [call.kwargs["input"] for call in embed.await_args_list] == [
        "分类：口味\n关键词：柠檬\n事实：吃酸", "分类：口味\n关键词：甜、酸\n事实：陈皮"]
    assert set(json.loads(out.read_bytes())["rows"]) == {"a", "b", "d"}
    previous = out.read_bytes(), out.stat().st_mtime_ns
    monkeypatch.setattr(builder, "_embedding_client", lambda: pytest.fail("已有向量不需凭据"))
    asyncio.run(builder.run(src, out))
    assert (out.read_bytes(), out.stat().st_mtime_ns) == previous


@pytest.mark.parametrize("corruption", ["model", "dimension", "vector"])
def test_stale_or_invalid_cache_rebuilt(tmp_path, builder, monkeypatch, corruption):
    src, out = tmp_path / "prefs.json", tmp_path / "vectors.json"
    embed = fake_client(builder, monkeypatch)
    source(src, entry("a", "爱甜"))
    asyncio.run(builder.run(src, out))
    data = json.loads(out.read_bytes())
    if corruption == "model":
        data["model"] = "older"
    elif corruption == "dimension":
        data["dim"] = 1024
    else:
        data["rows"]["a"]["vector"] = [0] * 2048
    out.write_text(json.dumps(data), encoding="utf-8")
    embed.reset_mock()
    asyncio.run(builder.run(src, out))
    embed.assert_awaited_once()
    assert json.loads(out.read_bytes())["rows"]["a"]["vector"] == [0.1] * 2048


def test_partial_failure_keeps_previous_index(tmp_path, builder, monkeypatch):
    src, out = tmp_path / "prefs.json", tmp_path / "vectors.json"
    embed = fake_client(builder, monkeypatch)
    source(src, entry("a", "爱甜"))
    asyncio.run(builder.run(src, out))
    previous = out.read_bytes()
    source(src, entry("a", "爱酸"), entry("b", "爱辣"))
    bad = SimpleNamespace(data=[SimpleNamespace(embedding=[float("nan")] * 2048)], model="embedding-3")
    embed.side_effect = [embed.return_value, bad]
    with pytest.raises(ValueError):
        asyncio.run(builder.run(src, out))
    assert out.read_bytes() == previous
    assert set(tmp_path.iterdir()) == {src, out}


def test_failed_replace_cleans_unique_temporary_files(tmp_path, builder, monkeypatch):
    src, out = tmp_path / "prefs.json", tmp_path / "vectors.json"
    fake_client(builder, monkeypatch)
    source(src, entry("a", "爱甜"))
    asyncio.run(builder.run(src, out))
    previous = out.read_bytes()
    source(src, entry("a", "爱辣"))
    attempts = []

    def fail_replace(temp_path, target):
        assert temp_path.parent == out.parent and target == out
        assert json.loads(temp_path.read_bytes())["rows"]["a"]["vector"]
        attempts.append(temp_path)
        raise PermissionError("目标文件繁忙")

    monkeypatch.setattr(builder.os, "replace", fail_replace)
    for _ in range(2):
        with pytest.raises(PermissionError):
            asyncio.run(builder.run(src, out))
    assert attempts[0] != attempts[1]
    assert out.read_bytes() == previous
    assert set(tmp_path.iterdir()) == {src, out}


@pytest.mark.parametrize("bad", [{}, {"entries": [entry("a", "爱甜"), entry("a", "爱酸")]}])
def test_invalid_source_preserves_cache(tmp_path, builder, monkeypatch, bad):
    src, out = tmp_path / "prefs.json", tmp_path / "vectors.json"
    src.write_text(json.dumps(bad), encoding="utf-8")
    out.write_bytes(b"previous")
    monkeypatch.setattr(builder, "_embedding_client", lambda: pytest.fail("应先校验源档"))
    with pytest.raises(ValueError):
        asyncio.run(builder.run(src, out))
    assert out.read_bytes() == b"previous"


def test_cli_precompute_uses_cache_without_bot_initialization(tmp_path, builder, monkeypatch):
    src, out = tmp_path / "prefs.json", tmp_path / "vectors.json"
    fake_client(builder, monkeypatch)
    source(src, entry("a", "爱甜"))
    asyncio.run(builder.run(src, out))
    result = subprocess.run([sys.executable, "-S", "scripts/run_tool.py", "precompute",
                             "preferences", "-i", str(src), "-o", str(out)],
                            cwd=ROOT, capture_output=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    assert "复用 1" in result.stdout and "生成 0" in result.stdout


def test_all_with_single_output_does_not_overwrite(tmp_path):
    out = tmp_path / "index.json"
    out.write_bytes(b"existing")
    result = subprocess.run([sys.executable, "-S", "scripts/run_tool.py", "precompute",
                             "--all", "-o", str(out)], cwd=ROOT, capture_output=True)
    assert result.returncode != 0 and out.read_bytes() == b"existing"
