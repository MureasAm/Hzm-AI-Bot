"""离线命令的输入、退出码与存储边界，不连接模型或读真实会话。"""
import json
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_all_offline_scripts_compile():
    # 独立的实验脚本不会随 run_tool 或 pytest 自动导入。
    for path in SCRIPTS.glob("*.py"):
        compile(path.read_bytes(), str(path), "exec")


def test_log_tools_use_session_files_and_ignore_invalid_rows(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import _common
    import persona_fingerprint
    import spot_check

    monkeypatch.setattr(_common, "DATA_DIR", tmp_path)
    monkeypatch.setattr(_common, "ensure_utf8_stdout", lambda: None)
    monkeypatch.setattr(spot_check, "OUT", tmp_path / "review.md")
    monkeypatch.setattr(sys, "argv", ["spot_check.py"])
    logs = tmp_path / "chat_log"
    logs.mkdir()
    row = {"kind": "private", "user": "你呢", "reply": "之前还在下雨", "session": "123", "t": 1}
    (logs / "123.jsonl").write_text("{bad\n" + json.dumps(row), encoding="utf-8")

    assert persona_fingerprint._baseline_texts() == [row["reply"]]
    spot_check.main()
    assert row["reply"] in spot_check.OUT.read_text(encoding="utf-8")


def test_cli_preserves_repeated_inputs_and_script_exit_code(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import persona_pipeline
    import proactive_ab
    import run_tool

    run_pipeline = AsyncMock()
    monkeypatch.setattr(persona_pipeline, "run", run_pipeline)
    parser = run_tool.build_parser()
    args = parser.parse_args(["persona-pipeline", "corpus", "-i", "a", "b", "-i", "c"])
    args.func(args)
    received = run_pipeline.await_args.args[0]
    assert received.input == ["a", "b", "c"]
    assert not received.apply

    seen = []
    monkeypatch.setattr(proactive_ab, "_run", lambda opts: seen.append(opts) or 3)
    args = parser.parse_args(["proactive-ab", "--case", "甲", "--case", "乙", "--n", "2"])
    with pytest.raises(SystemExit) as result:
        args.func(args)
    assert result.value.code == 3
    assert seen[0].case == ["甲", "乙"]
    assert seen[0].n == 2


def test_legacy_input_is_never_the_vector_default(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import generate_persona
    import generate_vectors

    with pytest.raises(SystemExit):
        generate_vectors._load_corpus(None)
    assert generate_persona._load_corpus(None) == generate_vectors.RAW_CORPUS
    assert all(row["statement"] for row in generate_vectors.RAW_CORPUS)


@pytest.mark.parametrize("fail", [False, True])
async def test_replay_isolates_daily_and_event_writes_and_closes_client(monkeypatch, tmp_path, fail):
    import openai
    from scripts import memory_v2_tool as tool
    from src.plugins.chatbot import daily_memory, event_memory, memory_v2

    live = tmp_path / "live"
    daily = daily_memory.DailyStore(live / "daily")
    monkeypatch.setattr(daily_memory, "_DEFAULT_STORE", daily)
    monkeypatch.setattr(event_memory, "EVENT_DIR", live / "events")
    monkeypatch.setattr(tool._common, "OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr(tool._common, "get_api_key", lambda name: "offline")
    client = AsyncMock()
    monkeypatch.setattr(openai, "AsyncOpenAI", lambda **kw: client)
    source = tmp_path / "turn.jsonl"
    source.write_text(json.dumps({"kind": "private", "session": "100", "user": "你好",
                                  "reply": "嗨", "t": 21607}), encoding="utf-8")

    async def extract(**kw):
        assert kw["session_id"] == "100:1"
        assert daily_memory._DEFAULT_STORE.base_dir != live / "daily"
        assert event_memory.EVENT_DIR != live / "events"
        if fail:
            raise RuntimeError("offline")
        return []

    monkeypatch.setattr(memory_v2, "extract_and_ingest", extract)
    out = tmp_path / "outputs" / "replay"
    if fail:
        with pytest.raises(RuntimeError, match="offline"):
            await tool.replay(paths=[source], limit=1, out_dir=out)
    else:
        result = await tool.replay(paths=[source], limit=1, out_dir=out)
        assert result["turns_replayed"] == 1
        assert json.loads((out / "replay_summary.json").read_text(encoding="utf-8")) == result
    client.close.assert_awaited_once()
    assert daily_memory._DEFAULT_STORE is daily
    assert event_memory.EVENT_DIR == live / "events"
    assert not live.exists()
