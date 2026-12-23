"""偏好卡的派生向量索引。离线工具和在线检索共用同一份文本格式。"""
import hashlib
import json
import math
from functools import lru_cache
from operator import itemgetter
from pathlib import Path


def embedding_text(entry: dict) -> str:
    keywords = '、'.join(entry.get('keywords') or ())
    return f"分类：{entry.get('category', '')}\n关键词：{keywords}\n事实：{entry['text']}"


def text_digest(text: str) -> str:
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def valid_vector(vector, dim: int) -> bool:
    if not isinstance(vector, (list, tuple)) or not vector or len(vector) != dim:
        return False
    try:
        return (all(type(x) in (int, float) and math.isfinite(x) for x in vector)
                and 0 < math.hypot(*vector) < math.inf)
    except OverflowError:
        return False


@lru_cache(maxsize=1)
def _read_index(path, signature, model, dim):
    # signature 随原子替换或就地更新而变；文件不变时复用已经归一化的卡片向量。
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    if (not isinstance(data, dict) or data.get('model') != model or data.get('dim') != dim
            or not isinstance(data.get('rows'), dict)):
        return {}
    index = {}
    for item_id, row in data['rows'].items():
        if not isinstance(row, dict) or not valid_vector(row.get('vector'), dim):
            continue
        vector = row['vector']
        norm = math.hypot(*vector)
        index[item_id] = (row.get('digest'), tuple(x / norm for x in vector))
    return index


def rank_preferences(entries, direct_ids, query_vector, *, limit, path: Path, model: str):
    """按余弦提名剩余名额。只从当前卡片取正文，索引缺项或内容过期可逐项跳过。"""
    if limit <= 0 or not isinstance(query_vector, (list, tuple)):
        return []
    dim = len(query_vector)
    if not valid_vector(query_vector, dim):
        return []
    try:
        stat = path.stat()
    except OSError:
        return []
    index = _read_index(path, (stat.st_ino, stat.st_mtime_ns, stat.st_size), model, dim)
    norm = math.hypot(*query_vector)
    query = tuple(x / norm for x in query_vector)
    scored = []
    for entry in entries:
        item_id = str(entry.get('id') or '')
        if item_id in direct_ids or item_id not in index:
            continue
        digest, vector = index[item_id]
        if digest != text_digest(embedding_text(entry)):
            continue
        score = sum(x * y for x, y in zip(query, vector))
        scored.append({'id': item_id, 'category': entry.get('category', ''),
                       'text': entry['text'], 'score': score})
    scored.sort(key=itemgetter('score'), reverse=True)
    return scored[:limit]
