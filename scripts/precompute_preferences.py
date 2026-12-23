"""从 preferences.json 增量生成偏好卡向量。运行 python scripts/run_tool.py precompute preferences。"""
import asyncio
import json
import os
import tempfile
from pathlib import Path

import _common


index = _common.load_chatbot_data_module("preference_index")
DIMENSION = 2048


def _source_texts(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("entries"), list):
        raise ValueError(f"{path} 缺少 entries 数组")
    texts = {}
    for entry in data["entries"]:
        item_id = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(item_id, str) or not item_id.strip() or item_id in texts:
            raise ValueError(f"偏好卡 id 缺失或重复：{item_id!r}")
        keywords = entry.get("keywords", [])
        if (not isinstance(entry.get("text"), str) or not entry["text"].strip()
                or not isinstance(entry.get("category", ""), str)
                or not isinstance(keywords, list) or not all(isinstance(k, str) for k in keywords)):
            raise ValueError(f"偏好卡 {item_id} 的正文、分类或关键词格式错误")
        texts[item_id] = index.embedding_text(entry)
    return texts


def _read_cache(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    if (isinstance(data, dict) and data.get("model") == _common.EMBEDDING_MODEL
            and data.get("dim") == DIMENSION and isinstance(data.get("rows"), dict)):
        return data
    return {}


def _embedding_client():
    from openai import AsyncOpenAI

    key = _common.get_api_key("ZHIPU_API_KEY")
    if not key:
        raise RuntimeError("需要为新增或已变更的偏好卡配置 ZHIPU_API_KEY")
    return AsyncOpenAI(api_key=key, base_url=_common.ZHIPU_BASE_URL)


def _write_index(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                      prefix=path.name + ".", suffix=".tmp", delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            json.dump(data, tmp, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
            tmp.write("\n")
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


async def run(input_file=None, output_file=None):
    src = Path(input_file or _common.PREFERENCES_FILE)
    dst = Path(output_file or _common.PREFERENCE_VECTOR_FILE)
    if src.resolve() == dst.resolve():
        raise ValueError("偏好源档和向量索引必须使用各自的路径")
    texts = _source_texts(src)
    previous = _read_cache(dst)
    cached_rows = previous.get("rows", {})
    rows, missing = {}, []
    for item_id, text in texts.items():
        digest = index.text_digest(text)
        cached = cached_rows.get(item_id)
        rows[item_id] = {"digest": digest}
        if (isinstance(cached, dict) and cached.get("digest") == digest
                and index.valid_vector(cached.get("vector"), DIMENSION)):
            rows[item_id]["vector"] = cached["vector"]
        else:
            missing.append(item_id)
    if missing:
        async with _embedding_client() as client:
            for item_id in missing:
                response = await client.embeddings.create(model=_common.EMBEDDING_MODEL, input=texts[item_id])
                vector = response.data[0].embedding
                if response.model != _common.EMBEDDING_MODEL or not index.valid_vector(vector, DIMENSION):
                    raise ValueError(f"偏好卡 {item_id} 返回的模型、维数或向量数值有误")
                rows[item_id]["vector"] = vector
    result = {"model": _common.EMBEDDING_MODEL, "dim": DIMENSION, "rows": rows}
    if result != previous:
        _write_index(dst, result)
    print(f"偏好卡 {len(texts)} 条，复用 {len(texts) - len(missing)} 条，生成 {len(missing)} 条。")


if __name__ == "__main__":
    _common.ensure_utf8_stdout()
    asyncio.run(run())
