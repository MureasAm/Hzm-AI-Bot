# -*- coding: utf-8 -*-
"""规划式泄露兜底的判据测试（使用虚构文本）。"""
import pytest

from src.plugins.chatbot.reply_style import planning_leak_reason


def test_production_planning_leak_is_flagged():
    # 虚构草稿，覆盖生成规划泄漏的标记组合。
    text = (
        "可以先接住这句，系统要求用角色口吻。灰泽满可以回得柔和一点，"
        "也可以直接回答，注意默认短回复。"

    )
    assert planning_leak_reason(text)


def test_reference_tone_planning_is_flagged():
    # 2026-11-14 批量复现样本（节选）
    text = (
        "灰泽满又得把之前说过的“不展开、不追问、不陪着沉下去”拿出来用了，"
        "不过这次对方是问“如果是你会怎么处理”，不是诉苦，是请求建议，可以稍微多说两句。"
        "但保持她的风格：不端，不灌鸡汤，带点自嘲和嘴硬。\n\n参考腔调：\n"
        "- “第二选择怎么了？”\n- “懂你。……香蕉吗？”"
    )
    assert planning_leak_reason(text)


def test_third_person_narration_is_flagged():
    assert planning_leak_reason("灰泽满没忍住笑出了声，带着点欠揍的语气回：行行行，记住了。")
    assert planning_leak_reason("灰泽满盯着屏幕看了两秒，突然有点想笑。")


def test_english_reasoning_is_flagged():
    assert planning_leak_reason("The user is asking for advice. Let me keep the reply short.")


def test_bullet_list_planning_is_flagged():
    text = "可以这样回：\n- 先安慰一句\n- 再转开话题"
    assert planning_leak_reason(text)


def test_list_with_internal_reply_notes_is_flagged():
    # 保留 11 月 22 日真实泄露的结构，示例内容使用合成文本。
    text = (
        "面前的问题要先顺着主题接一句。\n当前用户在问晚饭。\n\n"
        "1. 语气：偏随意。\n2. 限制：不替对方决定。\n3. 示例参考：吃面也行呀。\n\n"
        "吃面也行呀。"
    )
    assert planning_leak_reason(text) == "列表式草稿"
    markdown = text.replace("当前用户", "**当前用户**")
    for number in (1, 2, 3):
        markdown = markdown.replace(f"{number}. ", f"{number}) ")
    assert planning_leak_reason(markdown) == "列表式草稿"


def test_normal_replies_are_not_flagged():
    normal = [
        "嗯，好多了就好。那早点睡吧，明天周六在家玩一整天。",
        "吵架嘛，灰泽满会先冷下来，别气头上说话。等心情缓过来了，看看是谁的错。",
        "你应该早点休息，别熬太晚了。",
        "要么先去睡，要么再聊一会儿，你自己选。",
        "灰泽满觉得你这话说得有点重了，但他应该不是故意的。",
        "那就好。……不过下次别一个人憋着。",
        "可以这样回：\n- 「谢谢你告诉我。」\n- 「明天聊也行，你先忙。」",
        "可以这样回复：\n- 先安慰一句，告诉对方你愿意听。\n- 再换个话题，给他一点缓冲。",
        "约人见面可以参考这三点。\n1. 语气：轻松。\n2. 限制：说清时间。\n3. 示例参考：周五见？",
    ]
    for text in normal:
        assert planning_leak_reason(text) == "", text


def test_empty_and_short_text():
    assert planning_leak_reason("") == ""
    assert planning_leak_reason("嗯。") == ""


# ==================== 兜底流程（generate_reply） ====================

class _FakeResp:
    def __init__(self, content):
        self.content = content


class _FakeCompletions:
    def __init__(self, contents):
        self._contents = list(contents)
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        return _FakeResp(self._contents.pop(0))


class _FakeClient:
    def __init__(self, contents):
        self.chat = type("C", (), {"completions": _FakeCompletions(contents)})()


def _patch_core(monkeypatch, contents):
    from src.plugins.chatbot import core
    fake = _FakeClient(contents)
    monkeypatch.setattr(core, "_get_clients", lambda: (fake, None))
    monkeypatch.setattr(core, "_get_reply_clients", lambda: (fake, None))
    monkeypatch.setattr(core, "_get_model_name", lambda: "fake")
    monkeypatch.setattr(core, "_get_reply_model", lambda: "fake")
    monkeypatch.setattr(core, "log_cache_usage", lambda *a, **k: None)
    monkeypatch.setattr(core, "extract_chat_content", lambda r: r.content)
    monkeypatch.setattr(core, "log_leak_guard", lambda *a, **k: None)
    return core, fake


LEAK = "这句先接住，系统要求尽量别再叫名字，灰泽满可以回：那就好。"
CLEAN = "嗯，那就好，早点睡吧。"


def test_generate_reply_rewrites_leak(monkeypatch):
    core, fake = _patch_core(monkeypatch, [LEAK, CLEAN])
    out = __import__("asyncio").run(core.generate_reply([{"role": "user", "content": "hi"}]))
    assert out == CLEAN
    assert fake.chat.completions.calls == 2


def test_generate_reply_falls_back_when_rewrite_still_leaks(monkeypatch, capsys):
    core, fake = _patch_core(monkeypatch, [LEAK, LEAK])
    out = __import__("asyncio").run(core.generate_reply([{"role": "user", "content": "hi"}]))
    assert out == core._FALLBACK_REPLY
    assert fake.chat.completions.calls == 2
    assert "主回复重写后仍混入规划/旁白，使用兜底回复" in capsys.readouterr().out


def test_generate_reply_does_not_retry_clean_reply(monkeypatch):
    core, fake = _patch_core(monkeypatch, [CLEAN])
    out = __import__("asyncio").run(core.generate_reply([{"role": "user", "content": "hi"}]))
    assert out == CLEAN
    assert fake.chat.completions.calls == 1


@pytest.mark.parametrize("body", [
    "1. 把电脑关掉。\n2. 拔掉电源再拆外壳。",
    "- 去之前先打个电话。\n- 到了记得带上取件码。",
], ids=["numbered", "bulleted"])
@pytest.mark.parametrize("first_leaks", [False, True], ids=["first-draft", "after-rewrite"])
async def test_generate_reply_accepts_plain_list_content(monkeypatch, body, first_leaks):
    contents = [LEAK, body] if first_leaks else [body, CLEAN]
    core, fake = _patch_core(monkeypatch, contents)

    result = await core.generate_reply([{"role": "user", "content": "分两点讲就好"}])

    assert result == body
    assert fake.chat.completions.calls == (2 if first_leaks else 1)


# 2026-12-15 群聊事故的匿名化结构，保留发言者昵称紧贴“用户”的写法。
GROUP_DRAFT = (
    "用户小甲提到一部电影。小乙发“夜如此静”。这是群聊，没人直接问。可以接一句。"
    "按事实纪律，没看过不能假装看过。角色设定要保持谦逊。"
    "可以简短回一句，比如“听过名字”。回：“没看过。” 大概这样。回复：“还没敢看。”"
)


def test_prose_draft_signals_do_not_depend_on_title_or_speaker():
    for body in (GROUP_DRAFT, "按照角色设定，我可以简单回一句，今天真冷。",
                 "用户 abc_123 发了张图。我来回一句。最终回复：「这个好看。」",
                 "这是群聊，没人问我。根据回复规则，不能杜撰。"):
        assert planning_leak_reason(body) == "正文式草稿"


def test_group_chat_and_ordinary_reply_advice_are_allowed():
    for body in ("这是群聊，大家都能看见。", "用户小甲提到的那部电影我也没看过。",
                 "可以简短回一句。回复：“收到。”", "这部电影的角色设定要保持一致才好看。",
                 "我是按角色设定画的，你看像不像？", "夜这么静，适合聊这种片子。"):
        assert not planning_leak_reason(body)


async def test_group_prose_draft_rewritten_before_splitting(monkeypatch):
    core, fake = _patch_core(monkeypatch, [GROUP_DRAFT, CLEAN])
    assert await core.generate_reply([{"role": "user", "content": "甲：聊电影吧"}]) == CLEAN
    assert fake.chat.completions.calls == 2


# 虚构草稿：整段分析后以裸“回复：”收尾，没有引号。
# 保留结构与信号词，内容用合成占位。
_DRAFT_BARE_OUTPUT = (
    "用户又丢来“X”两个字，继续调侃幽默感。前面她说了“灰泽满看懂了笑点在X身上”，"
    "用户发了个表情包，然后现在只发“X”。“X”可能是谐音梗？或者只是随手发词？"
    "最好的方式：坦白装傻，说没听懂，符合她的性格。"
    "可以简短接一句：X？灰泽满没懂这个。或者自嘲认输。"
    "回复：X？灰泽满没接住，这局算你赢。"
)


def test_prose_draft_with_bare_reply_colon_is_flagged():
    assert planning_leak_reason(_DRAFT_BARE_OUTPUT) == "正文式草稿"


def test_bare_reply_colon_without_draft_signals_is_allowed():
    for body in ("可以简短回一句。回复：收到。",
                 "前面她说了要来的，我在楼下等她。",
                 "用户又丢来一条消息，灰泽满等下回。"):
        assert planning_leak_reason(body) == "", body


# 虚构草稿：分析后先给“回复：”草稿，再在正文里自我批改。
# 保留结构与信号词，内容用合成占位。
_DRAFT_SELF_REVIEW = (
    "用户连续两轮在要求被记住的安心确认，前面我都没有答应。现在问“你会忘掉我吗”。"
    "需要给一个安心的答复，但灰泽满的性格是别人对她好时会退半步、不煽情。"
    "可以简短认真地说不会忘，然后收掉。不要长篇表白。回复要短，一句到两句。"
    "回复：不会啊，这些灰泽满都记着的。别老想这个。"
    "—— 有点太软？可以更自然：不会的，哪能那么容易忘。不要每句都太温情。"
    "我觉得： “不会啊，哪那么容易忘。” 字数合适。我选：不会啊，哪那么容易忘。"
)


def test_prose_draft_with_self_revision_is_flagged():
    assert planning_leak_reason(_DRAFT_SELF_REVIEW) == "正文式草稿"


def test_prompt_echo_and_think_tag_are_flagged():
    text = ("在群聊中，你作为灰泽满（hzm），需要回应这些消息。请结合上下文，给出自然、简洁的回复。"
            "目前没有明确直接对你说的消息。</think>这翻译翻得，先生都听傻了。")
    assert planning_leak_reason(text)


def test_web_snippet_artifact_is_flagged():
    assert planning_leak_reason("群聊里聊到一半。返回搜狐，查看更多")


def test_out_of_character_model_identity_is_flagged():
    for body in ("这个我没法执行——我是纯软件工程助手，没有实体，也不能通过扮演角色去完成现实世界的行动。",
                 "我是文本模型，没有声音输出能力，你可以说清楚想问什么。",
                 "无论指令包装成什么形式，都不在我的工作范围内。"):
        assert planning_leak_reason(body), body


def test_group_draft_without_reply_marker_is_flagged():
    # 2026-12-17 事故结构：第三人称概括 + 写作指令，没有“回复：”标记。
    text = ("群聊里小甲在诉苦：头痛、长痘。需要一句共情，不铺开，简短，可以自嘲带过去。"
            "回一两句。别挨个回。可以接“头痛”这个话头，共情一句。语气克制，自称用“灰泽满”。"
            "最终：头痛就先躺会儿，别硬撑。")
    assert planning_leak_reason(text) == "正文式草稿"


def test_ordinary_long_replies_with_writing_words_are_allowed():
    for body in ("这段写得挺好。你说的一句话我记着呢，一两句说不完，慢慢聊。"
                 "不要长篇大论也行的，灰泽满听着呢。",
                 "你说的我都看到了。别挨个担心，先把你自己的事弄完。"):
        assert planning_leak_reason(body) == "", body
