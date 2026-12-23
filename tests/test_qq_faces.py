"""QQ 内置表情（face）→ 含义文字的提取。

背景：NapCat 有时**不给 faceText**，只剩一个裸 id，于是消息变成 `[表情：QQ表情6]`，
模型完全不知道那是什么表情。`qq_faces.py` 那张表就是给这种情况兜底。

**表本身别再手抄**：从 QQ 客户端自己的表情配置提取
`<QQNT>/resources/app/resource/default-emojis/default_config.json`，
规则是 `face id = qzoneCode - 100`（经典 100-199）/ `qzoneCode - 10000`（新表情）。
**别用 `emojiId`**——那是面板自己的编号，和消息里的 face id 不是一回事（0/14 正好相反）。
"""
import pytest

from src.plugins import chatbot as entry  # 包 __init__ 本身就是事件入口模块
from src.plugins.chatbot.qq_faces import QQ_FACE_NAMES, face_name


class _Seg:
    def __init__(self, type_, data):
        self.type = type_
        self.data = data


class TestFaceNameTable:
    def test_table_not_empty(self):
        assert len(QQ_FACE_NAMES) > 200, "表太小了，多半是提取规则用错（比如用了 emojiId）"

    @pytest.mark.parametrize("fid,expect", [
        (6, "害羞"),        # 用户实际遇到的 case
        (0, "微笑"),
        (14, "惊讶"),       # 配置里 emojiId=14 是"微笑"；消息里的 14 必须是"惊讶"
        (13, "呲牙"),
        (74, "便便"),
        (76, "太阳"),
        (311, "打call"),
    ])
    def test_known_ids(self, fid, expect):
        assert face_name(fid) == expect

    def test_unknown_id_returns_empty(self):
        assert face_name(99999) == ""

    def test_bad_input_returns_empty(self):
        assert face_name("abc") == ""
        assert face_name(None) == ""
        assert face_name("") == ""

    def test_accepts_string_id(self):
        # OneBot 的 face id 常常是字符串
        assert face_name("6") == "害羞"


class TestExtractFaceText:
    """`_extract_face_text` 的三条路径：raw.faceText 优先 → id 查表 → 裸 id 兜底。"""

    def test_raw_dict_face_text_preferred(self):
        seg = _Seg("face", {"id": "6", "raw": {"faceIndex": 6, "faceText": "/比爱心"}})
        assert entry._extract_face_text([seg]) == "比爱心"

    def test_raw_python_repr_string(self):
        seg = _Seg("face", {"id": "6", "raw": "{'faceIndex': 6, 'faceText': '/害羞'}"})
        assert entry._extract_face_text([seg]) == "害羞"

    def test_raw_json_string(self):
        seg = _Seg("face", {"id": "6", "raw": '{"faceIndex": 6, "faceText": "/流泪"}'})
        assert entry._extract_face_text([seg]) == "流泪"

    def test_fallback_to_id_table(self):
        # 实测形态：NapCat 不给 raw/faceText，只剩 id → 以前变成"QQ表情6"
        seg = _Seg("face", {"id": "6"})
        assert entry._extract_face_text([seg]) == "害羞"

    def test_unknown_id_keeps_raw_id_text(self):
        seg = _Seg("face", {"id": "99999"})
        assert entry._extract_face_text([seg]) == "QQ表情99999"

    def test_no_face_segment_returns_empty(self):
        assert entry._extract_face_text([_Seg("text", {"text": "在吗"})]) == ""

    def test_first_face_wins(self):
        segs = [_Seg("face", {"id": "6"}), _Seg("face", {"id": "14"})]
        assert entry._extract_face_text(segs) == "害羞"


@pytest.mark.parametrize("raw,pure", [
    ("[表情：可怜]", True),
    ("[表情：可怜]\n[表情：偷笑]", True),
    ("🤭[表情：可怜]❤️", True),
    ("🫠[表情：可怜]🇨🇳", True),
    ("[表情：可怜]\n小满你爱吃什么？\n[表情：偷笑]", False),
    ("[表情：可怜]小满你爱吃什么？[表情：偷笑]", False),
    ("[表情：可怜\n小满你爱吃什么？]", False),
])
def test_only_complete_face_tokens_skip_retrieval(raw, pure):
    from src.plugins.chatbot.session_memory import is_emoji_msg

    assert is_emoji_msg(raw) is pure


def test_emotion_description_with_a_request_keeps_its_topic():
    from src.plugins.chatbot import core, reply_style

    assert not reply_style.is_emotion_only_query("用户发了疑惑表情，询问灰泽满多高")
    assert not reply_style.is_emotion_only_query("用户发问这个表情有什么用法")
    assert core._face_aware_query("你多高？🤔", "用户发了个疑惑的表情") == "你多高？🤔"


async def test_retrieval_reads_the_entire_mixed_batch_even_if_probe_only_described_a_face(monkeypatch):
    from src.plugins.chatbot import core

    raw = "[表情：可怜]\n今晚吃啥\n算了，你平时最爱点哪道菜？\n[表情：偷笑]"
    seen = {}

    async def classify(client, query, history, behaviors, **kwargs):
        seen["raw"] = query
        return {"behavior": "", "classification_ok": True}

    async def embed(client, query):
        seen["embedded"] = query
        return [1.0]

    async def materials(context, vector, client, **kwargs):
        seen["materials"] = context.query
        return {"corpus_items": [], "behavior_items": [], "preference_items": [{"id": "food"}]}

    monkeypatch.setattr(core, "classify_l3", classify)
    monkeypatch.setattr(core, "embed_query", embed)
    monkeypatch.setattr(core, "retrieve_contextual_materials", materials)
    result = await core.gather_retrieval(raw, "用户发了个偷笑的表情", "", None, None)
    assert seen == {"raw": raw, "embedded": raw, "materials": raw}
    assert result["preference_items"] == [{"id": "food"}]
