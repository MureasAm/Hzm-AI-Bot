import json
from types import SimpleNamespace

import pytest

from src.plugins.chatbot.retrieval_context import (
    MaterialCandidate, RetrievalContext, select_materials,
)


class Client:
    def __init__(self, content):
        self.content = content
        self.calls = []
        self.chat = SimpleNamespace(completions=self)

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.content, Exception):
            raise self.content
        try:
            payload = json.loads(kwargs['messages'][-1]['content'])
        except ValueError:
            payload = {}
        content = (json.dumps({'checks': [{'index': row['index'], 'entailed': True, 'answers': True}
                                         for row in payload['待核对事实']]})
                   if '待核对事实' in payload else self.content)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=None)


def test_shared_context_preserves_original_and_reference_interpretation():
    ctx = RetrievalContext.from_probe(
        '我只是引用“你几岁”，不是问你', '用户在引用别人的年龄问题',
        '用户：电影里的人物看起来很年轻',
        {'target': '电影人物', 'speech_act': 'factual_statement', 'pragmatic_confidence': .9},
        is_group=True, addressed=False,
    )
    assert ctx.raw_text == '我只是引用“你几岁”，不是问你'
    assert ctx.query == '用户在引用别人的年龄问题'
    note = ctx.note()
    assert all(text in note for text in ('不是问你', '电影人物', '电影里的人物', 'factual_statement'))
    assert ctx.is_group and not ctx.addressed


def test_independent_task_description_is_shared_with_material_decisions():
    ctx = RetrievalContext('这个应该怎么处理', response_task='用户在咨询通用操作方法，不是在问她的经历',
                           response_scope='general_task')
    assert json.loads(ctx.note())['独立任务理解'] == ctx.response_task
    assert json.loads(ctx.note())['回答范围参考'] == 'general_task'


async def test_one_selection_distinguishes_channels_and_uses_full_context():
    ctx = RetrievalContext('那后来呢', resolved_text='追问灰泽满室友后来如何', history='用户：你室友上次那件事呢')
    client = Client('{"keep":["C2","C3","C4"],"disputed":[]}')
    candidates = [MaterialCandidate('preference', 'food', '她喜欢甜食'),
                  MaterialCandidate('corpus', '42', '她的室友向她问起醉酒'),
                  MaterialCandidate('core_story', 'school', '她当时上学的经历'),
                  MaterialCandidate('term', '女室友', '女室友的圈内含义')]
    selected = await select_materials(client, ctx, candidates, model='fake')
    assert selected.available
    assert selected.selected == frozenset({('corpus', '42'), ('core_story', 'school'), ('term', '女室友')})
    assert len(client.calls) == 1
    assert client.calls[0]['response_format'] == {'type': 'json_object'}
    prompt = json.dumps(client.calls[0]['messages'], ensure_ascii=False)
    assert all(text in prompt for text in ('那后来呢', '追问灰泽满室友后来如何', '上次那件事', 'preference', 'corpus'))


async def test_limits_and_disputed_evidence_are_validated_per_source():
    client = Client('```json\n{"keep":["C1","C1","C2","C3","C4","C5","C6"],"disputed":["C1"]}\n```')
    candidates = [MaterialCandidate('event', 'old-cat', '用户以前说养猫'),
                  MaterialCandidate('core_story', 'a', '经历甲'), MaterialCandidate('core_story', 'b', '经历乙'),
                  MaterialCandidate('corpus', 'a', '背景甲'), MaterialCandidate('corpus', 'b', '背景乙'),
                  MaterialCandidate('corpus', 'c', '背景丙')]
    selected = await select_materials(client, RetrievalContext('我没养过猫，你记错了'), candidates, model='fake')
    assert selected.selected == frozenset({('event', 'old-cat'), ('core_story', 'a'), ('corpus', 'a'), ('corpus', 'b')})
    assert selected.disputed == frozenset({('event', 'old-cat')})


async def test_entity_surface_mapping_must_be_anchored_in_raw_message():
    client = Client('{"keep":["C1","C2"],"mentions":{"C1":"东野","C2":"另一个名字"}}')
    selected = await select_materials(client, RetrievalContext('东野写过什么'), [
        MaterialCandidate('wiki', '东野圭吾', '作者东野圭吾'),
        MaterialCandidate('wiki', '初音未来', '虚拟歌手初音未来')], model='fake')
    assert selected.entity_mentions == {'东野圭吾': '东野'}


@pytest.mark.parametrize('content', [RuntimeError('offline'), '{"keep":[', '[]', '{"wrong":[]}',
                                      '{"keep":[true,"C99","unknown"]}'])
async def test_unusable_decision_does_not_authorize_keyword_candidates(content):
    selected = await select_materials(Client(content), RetrievalContext('这句话狗屁不通'), [
        MaterialCandidate('preference', 'animals', '她喜欢动物')], model='fake')
    assert not selected.available
    assert not selected.selected


async def test_empty_pool_needs_no_model_and_is_not_a_failure():
    client = Client(AssertionError('must not call'))
    selected = await select_materials(client, RetrievalContext('你好'), [], model='fake')
    assert selected.available and not selected.selected and not client.calls


async def test_disputed_event_alone_is_valid_evidence_not_silently_lost():
    selected = await select_materials(Client('{"keep":[],"disputed":["C1"]}'),
        RetrievalContext('我没养过猫'), [MaterialCandidate('event', 'old', '用户以前说养猫')], model='fake')
    assert selected.selected == selected.disputed == frozenset({('event', 'old')})


@pytest.mark.parametrize('disputed', [None, '1', 1, True, {}, {'index': 'C1'}])
async def test_malformed_disputed_field_cannot_downgrade_an_event_to_confirmed_fact(disputed):
    response = json.dumps({'keep': ['C1'], 'disputed': disputed})
    selected = await select_materials(Client(response), RetrievalContext('这件事你记错了'), [
        MaterialCandidate('event', 'old', '用户以前说养猫')], model='fake')
    assert not selected.available
    assert not selected.selected and not selected.disputed


@pytest.mark.parametrize('disputed', [[True], ['unknown'], [99], [0, -1]])
async def test_nonempty_disputed_with_no_valid_event_index_is_unusable(disputed):
    response = json.dumps({'keep': ['C1'], 'disputed': disputed})
    selected = await select_materials(Client(response), RetrievalContext('这件事你记错了'), [
        MaterialCandidate('event', 'old', '用户以前说养猫')], model='fake')
    assert not selected.available and not selected.selected


async def test_legacy_event_response_without_disputed_field_remains_compatible():
    selected = await select_materials(Client('{"keep":["C1"]}'), RetrievalContext('还记得那次吗'), [
        MaterialCandidate('event', 'old', '用户以前说养猫')], model='fake')
    assert selected.available and selected.selected == frozenset({('event', 'old')})
    assert not selected.disputed


async def test_independent_needs_prevent_candidates_from_redefining_the_task():
    client = Client('{"keep":["C1"]}')
    context = RetrievalContext('只问她喜欢吃什么', needs=('preference',))
    selected = await select_materials(client, context, [
        MaterialCandidate('corpus', 'old', '她过去生病吃药的经历'),
        MaterialCandidate('preference', 'food', '她的食物偏好')], model='fake')
    assert selected.selected == frozenset({('preference', 'food')})
    offered = json.loads(client.calls[0]['messages'][-1]['content'])['候选材料']
    assert [candidate['来源'] for candidate in offered] == ['preference']


async def test_explicit_no_material_need_requires_no_candidate_judge():
    client = Client(AssertionError('must not let offered stories invent a need'))
    selected = await select_materials(client, RetrievalContext('请改写这句引文', needs=()), [
        MaterialCandidate('corpus', 'old', '她过去的经历'),
        MaterialCandidate('memory_hint', 'ritual', '用户的晚安约定')], model='fake')
    assert selected.available and not selected.selected and not client.calls


class ResponseSequence(Client):
    def __init__(self, responses):
        super().__init__('')
        self.responses = responses

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        content = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        if isinstance(content, Exception):
            raise content
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))], usage=None)


@pytest.mark.parametrize("reverse", [False, True])
async def test_offer_labels_are_the_only_identity_through_selection_repair_and_review(reverse):
    # 数据库键恰好是另一行的序号；筛选后的编号只指向本请求展示的那一行。
    candidates = [MaterialCandidate("corpus", "2", "她养过猫。"),
                  MaterialCandidate("corpus", "1", "她养过狗。")]
    if reverse:
        candidates.reverse()
    target = candidates[1]
    proof = {"index": "C2", "fact": target.text, "quote": target.text, "relation": "direct"}
    client = ResponseSequence([
        json.dumps({"keep": [target.item_id], "evidence": [{**proof, "index": target.item_id}]}),
        json.dumps({"keep": ["C2"], "evidence": [proof]}),
        '{"checks":[{"index":"C2","entailed":true,"answers":true}]}',
    ])
    decision = await select_materials(client, RetrievalContext("她养过什么？"), candidates,
                                      model="offline", require_evidence=True)
    assert decision.available and decision.selected == {("corpus", target.item_id)}
    assert decision.evidence[("corpus", target.item_id)]["quote"] == target.text
    offered = json.loads(client.calls[0]["messages"][1]["content"])["候选材料"]
    assert [row["编号"] for row in offered] == ["C1", "C2"]
    assert all("id" not in row for row in offered)
    assert client.calls[1]["messages"][1] == client.calls[0]["messages"][1]
    reviewed = json.loads(client.calls[2]["messages"][1]["content"])["待核对事实"]
    assert [(row["index"], row["原文"]) for row in reviewed] == [("C2", target.text)]


@pytest.mark.parametrize("invalid", [1, "1", True, "C0", "C2", "C01", "c1", " C1", "arbitrary-db-id"])
async def test_selection_rejects_unoffered_labels_even_beside_a_valid_one(invalid):
    client = Client(json.dumps({"keep": ["C1", invalid]}))
    decision = await select_materials(client, RetrievalContext("你好"),
        [MaterialCandidate("term", "arbitrary-db-id", "猫")], model="offline")
    assert not decision.available and not decision.selected and decision.attempts == 2


@pytest.mark.parametrize('decision', [
    {'keep': ['C1']},
    {'keep': ['C1'], 'evidence': []},
    {'keep': ['C1'], 'evidence': [{'index': 'C1', 'fact': '她见过海豹', 'quote': '她见过活海豹', 'relation': 'direct'}]},
    {'keep': ['C1'], 'evidence': [{'index': 'C1', 'fact': '', 'quote': '她在码头看过海豹', 'relation': 'direct'}]},
])
async def test_corpus_without_valid_source_evidence_cannot_authorize_a_fact(decision):
    selected = await select_materials(Client(json.dumps(decision)), RetrievalContext('你见过海豹吗'), [
        MaterialCandidate('corpus', 'seal', '她在码头看过海豹。')], model='fake', require_evidence=True)
    assert not selected.available and not selected.selected


@pytest.mark.parametrize('query,text,fact,quote', [
    ('你见过海豹吗', '她在码头看过一只海豹。', '她看过海豹', '在码头看过一只海豹'),
    ('你学过钢琴吗', '她说自己从来没学过钢琴。', '她没有学过钢琴', '从来没学过钢琴'),
    ('你和室友关系怎么样', '她此前说室友是多年的好朋友。', '她此前称室友是多年好友', '室友是多年的好朋友'),
    ('你有多高', '她被问到身高时自报一米六。', '她此前自报身高一米六', '自报一米六'),
])
async def test_corpus_direct_evidence_can_support_recorded_positive_or_negative_fact(query, text, fact, quote):
    client = Client(json.dumps({'keep': ['C1'], 'evidence': [
        {'index': 'C1', 'fact': fact, 'quote': quote, 'relation': 'direct'}]}))
    selected = await select_materials(client, RetrievalContext(query), [
        MaterialCandidate('corpus', 'fact', text)], model='fake', require_evidence=True)
    assert selected.available and selected.selected == frozenset({('corpus', 'fact')})
    assert selected.evidence[('corpus', 'fact')]['quote'] == quote
    assert len(client.calls) == selected.attempts == 2


@pytest.mark.parametrize('query,text,fact,quote,relation', [
    ('你见过海豹吗', '她闻过朋友买的海豹玩偶。', '她闻过玩偶', '闻过朋友买的海豹玩偶', 'topic_only'),
    ('你在音乐节上唱过歌吗', '她去参加了音乐节。', '她没有在音乐节上唱歌', '参加了音乐节', 'unsupported'),
])
async def test_shared_object_word_or_unrecorded_negation_is_not_direct_fact_support(query, text, fact, quote, relation):
    client = Client(json.dumps({'keep': ['C1'], 'evidence': [
        {'index': 'C1', 'fact': fact, 'quote': quote, 'relation': relation}]}))
    selected = await select_materials(client, RetrievalContext(query), [
        MaterialCandidate('corpus', 'nearby', text)], model='fake', require_evidence=True)
    assert selected.available and not selected.selected
    assert len(client.calls) == 1


async def test_evidence_quote_cannot_be_borrowed_from_another_candidate():
    selected = await select_materials(Client(json.dumps({'keep': ['C1'], 'evidence': [
        {'index': 'C1', 'fact': '她见过海豹', 'quote': '她见过一只海豹', 'relation': 'direct'}]})),
        RetrievalContext('你见过海豹吗'), [MaterialCandidate('corpus', 'toy', '她买过海豹玩偶。'),
                                         MaterialCandidate('corpus', 'animal', '她见过一只海豹。')],
        model='fake', require_evidence=True)
    assert not selected.available and not selected.selected


@pytest.mark.parametrize('quote', ['她在码头见过海豹', '原文后半段才有这句话'])
async def test_quote_must_be_contiguous_in_the_text_actually_offered_to_the_model(quote):
    text = '她在\n码头见过海豹。' + '填' * 650 + '原文后半段才有这句话'
    decision = {'keep': ['C1'], 'evidence': [
        {'index': 'C1', 'fact': '她见过海豹', 'quote': quote, 'relation': 'direct'}]}
    selected = await select_materials(Client(json.dumps(decision)), RetrievalContext('你见过海豹吗'), [
        MaterialCandidate('corpus', 'seal', text)], model='fake', require_evidence=True)
    assert not selected.available and not selected.selected


async def test_duplicate_evidence_cannot_choose_between_conflicting_relations():
    decision = {'keep': ['C1'], 'evidence': [
        {'index': 'C1', 'fact': '她买过玩偶', 'quote': '她买过海豹玩偶', 'relation': 'topic_only'},
        {'index': 'C1', 'fact': '她见过活海豹', 'quote': '她买过海豹玩偶', 'relation': 'direct'}]}
    selected = await select_materials(Client(json.dumps(decision)), RetrievalContext('你见过海豹吗'), [
        MaterialCandidate('corpus', 'seal', '她买过海豹玩偶。')], model='fake', require_evidence=True)
    assert not selected.available and not selected.selected


async def test_canonical_string_index_is_bound_to_the_same_evidence_source():
    decision = {'keep': ['C1'], 'evidence': [
        {'index': 'C1', 'fact': '她见过海豹', 'quote': '她见过海豹', 'relation': 'direct'}]}
    selected = await select_materials(Client(json.dumps(decision)), RetrievalContext('你见过海豹吗'), [
        MaterialCandidate('corpus', 'seal', '她见过海豹。')], model='fake', require_evidence=True)
    assert selected.available and selected.selected == frozenset({('corpus', 'seal')})


async def test_schema_repair_is_bounded_and_each_response_is_metered(monkeypatch):
    from src.plugins.chatbot import retrieval_context as context_module
    usage = []
    monkeypatch.setattr(context_module, 'log_cache_usage', lambda response, tag: usage.append(tag))
    valid = json.dumps({'keep': ['C1'], 'evidence': [
        {'index': 'C1', 'fact': '她见过海豹', 'quote': '她见过海豹', 'relation': 'direct'}]})
    client = ResponseSequence(['{"keep": ["C1"]}', valid,
                               '{"checks":[{"index":"C1","entailed":true,"answers":true}]}'])
    selected = await select_materials(client, RetrievalContext('你见过海豹吗'), [
        MaterialCandidate('corpus', 'seal', '她见过海豹。')], model='fake', require_evidence=True)
    assert selected.available and selected.selected
    assert len(client.calls) == len(usage) == selected.attempts == 3
    assert '补救' in usage[1] and '事实复核' in usage[2]


async def test_bad_schema_stops_after_one_repair_and_valid_empty_never_retries():
    bad = ResponseSequence(['{"keep":"1"}'])
    candidates = [MaterialCandidate('corpus', 'seal', '她见过海豹。')]
    failed = await select_materials(bad, RetrievalContext('你见过海豹吗'), candidates,
                                    model='fake', require_evidence=True)
    assert not failed.available and not failed.selected and len(bad.calls) == 2
    empty = ResponseSequence(['{"keep":[]}'])
    selected = await select_materials(empty, RetrievalContext('你见过海豹吗'), candidates,
                                      model='fake', require_evidence=True)
    assert selected.available and not selected.selected and len(empty.calls) == 1


async def test_preferences_can_support_recommendations_without_corpus_fact_evidence():
    selected = await select_materials(Client('{"keep":["C1"]}'), RetrievalContext('按你的口味推荐一本小说'), [
        MaterialCandidate('preference', 'genre', '她喜欢悬疑推理小说。')], model='fake')
    assert selected.available and selected.selected == frozenset({('preference', 'genre')})


class RawResponseSequence(Client):
    def __init__(self, responses):
        super().__init__('')
        self.responses = responses

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        response = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        if isinstance(response, Exception):
            raise response
        return response


@pytest.mark.parametrize('first_response', [
    SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=''))]),
    SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=None))]),
    SimpleNamespace(choices=None), SimpleNamespace(choices=[]), SimpleNamespace(choices=[None]),
])
async def test_unusable_response_body_gets_at_most_one_format_repair(first_response):
    valid = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({
        'keep': ['C1'], 'evidence': [{'index': 'C1', 'fact': '她见过海豹',
                                 'quote': '她见过海豹', 'relation': 'direct'}]})))])
    reviewed = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
        content='{"checks":[{"index":"C1","entailed":true,"answers":true}]}'))])
    client = RawResponseSequence([first_response, valid, reviewed])
    selected = await select_materials(client, RetrievalContext('你见过海豹吗'), [
        MaterialCandidate('corpus', 'seal', '她见过海豹。')], model='fake', require_evidence=True)
    assert selected.available and selected.selected == frozenset({('corpus', 'seal')})
    assert selected.attempts == len(client.calls) == 3


async def test_repeated_missing_body_stops_after_one_repair_but_api_error_does_not_retry():
    candidates = [MaterialCandidate('preference', 'genre', '她喜欢推理小说')]
    bad = RawResponseSequence([SimpleNamespace(choices=None)])
    result = await select_materials(bad, RetrievalContext('按你的口味推荐小说'), candidates, model='fake')
    assert not result.available and not result.selected
    assert result.attempts == len(bad.calls) == 2
    offline = RawResponseSequence([RuntimeError('HTTP 503'), SimpleNamespace(choices=[])])
    result = await select_materials(offline, RetrievalContext('按你的口味推荐小说'), candidates, model='fake')
    assert not result.available and result.attempts == len(offline.calls) == 1


@pytest.mark.parametrize('query,text,fact,entailed,answers', [
    ('你今天和室友见面了吗', '她此前说室友是多年的好朋友。', '她此前说室友是多年好友', True, False),
    ('你自己见过海豹吗', '她听朋友讲过在港口见海豹的事。', '她自己没有见过海豹', False, False),
])
async def test_independent_review_can_remove_direct_labeled_fact_with_genuine_quote(query, text, fact, entailed, answers):
    initial = json.dumps({'keep': ['C1'], 'evidence': [
        {'index': 'C1', 'fact': fact, 'quote': text, 'relation': 'direct'}]})
    review = json.dumps({'checks': [{'index': 'C1', 'entailed': entailed, 'answers': answers}]})
    client = ResponseSequence([initial, review])
    selected = await select_materials(client, RetrievalContext(query), [
        MaterialCandidate('corpus', 'fact', text)], model='fake', require_evidence=True)
    assert selected.available and not selected.selected and not selected.evidence
    assert selected.attempts == len(client.calls) == 2
    assert selected.verification[('corpus', 'fact')] == {'entailed': entailed, 'answers': answers}
    second = client.calls[1]['messages']
    assert len(second) == 2 and all(message['role'] != 'assistant' for message in second)
    payload = json.loads(second[-1]['content'])
    assert payload['原话'] == query
    assert payload['待核对事实'][0]['fact'] == fact and payload['待核对事实'][0]['原文'] == text
    assert 'relation' not in json.dumps(payload)


async def test_review_preserves_supported_limited_answer_and_does_not_rewrite_fact(monkeypatch):
    from src.plugins.chatbot import retrieval_context as module
    usage = []
    monkeypatch.setattr(module, 'log_cache_usage', lambda response, tag: usage.append(tag))
    source = '她说那次没有登台唱歌。'
    fact = '她此前说那次没有登台唱歌'
    initial = json.dumps({'keep': ['C1'], 'evidence': [
        {'index': 'C1', 'fact': fact, 'quote': source, 'relation': 'direct'}]})
    client = ResponseSequence([initial, '{"checks":[{"index":"C1","entailed":true,"answers":true,"fact":"新增的事"}]}'])
    selected = await select_materials(client, RetrievalContext('那次你上台唱了哪首歌'), [
        MaterialCandidate('corpus', 'fact', source)], model='fake', require_evidence=True)
    assert selected.selected == frozenset({('corpus', 'fact')})
    assert selected.evidence[('corpus', 'fact')]['fact'] == fact
    assert selected.attempts == len(usage) == 2 and '事实复核' in usage[-1]


@pytest.mark.parametrize('review', [
    {}, {'checks': []}, {'checks': {}},
    {'checks': [{'index': 'C1', 'entailed': 'true', 'answers': True}]},
    {'checks': [{'index': 'C1', 'entailed': 1, 'answers': True}]},
    {'checks': [{'index': 'C1', 'entailed': True}]},
    {'checks': [{'index': True, 'entailed': True, 'answers': True}]},
    {'checks': [{'index': 1.0, 'entailed': True, 'answers': True}]},
    {'checks': [{'index': 'C2', 'entailed': True, 'answers': True}]},
    {'checks': [{'index': 'C1', 'entailed': True, 'answers': True},
                {'index': 'C1', 'entailed': False, 'answers': False}]},
])
async def test_invalid_review_cannot_add_facts_skip_items_or_retry(review):
    initial = json.dumps({'keep': ['C1'], 'evidence': [
        {'index': 'C1', 'fact': '她见过海豹', 'quote': '她见过海豹', 'relation': 'direct'}]})
    client = ResponseSequence([initial, json.dumps(review)])
    selected = await select_materials(client, RetrievalContext('你见过海豹吗'), [
        MaterialCandidate('corpus', 'first', '她见过海豹。'),
        MaterialCandidate('corpus', 'not-selected', '她还见过鲸鱼。')], model='fake', require_evidence=True)
    assert not selected.available and not selected.selected
    assert selected.attempts == len(client.calls) == 2


async def test_review_http_error_does_not_start_another_call():
    initial = json.dumps({'keep': ['C1'], 'evidence': [
        {'index': 'C1', 'fact': '她见过海豹', 'quote': '她见过海豹', 'relation': 'direct'}]})
    client = ResponseSequence([initial, RuntimeError('HTTP 503')])
    selected = await select_materials(client, RetrievalContext('你见过海豹吗'), [
        MaterialCandidate('corpus', 'seal', '她见过海豹。')], model='fake', require_evidence=True)
    assert not selected.available and not selected.selected
    assert selected.attempts == len(client.calls) == 2


async def test_review_must_cover_every_selected_item_and_keep_original_indices():
    decision = {'keep': ['C1', 'C2'], 'evidence': [
        {'index': 'C1', 'fact': '她去过北京', 'quote': '她去过北京', 'relation': 'direct'},
        {'index': 'C2', 'fact': '她去过上海', 'quote': '她去过上海', 'relation': 'direct'}]}
    candidates = [MaterialCandidate('corpus', 'beijing', '她去过北京。'),
                  MaterialCandidate('corpus', 'shanghai', '她去过上海。')]
    client = ResponseSequence([json.dumps(decision), '{"checks":[{"index":"C1","entailed":true,"answers":true}]}'])
    selected = await select_materials(client, RetrievalContext('你去过哪些城市'), candidates,
                                      model='fake', require_evidence=True)
    assert not selected.available and not selected.selected and len(client.calls) == 2
    decision['keep'] = ['C2']
    decision['evidence'] = decision['evidence'][1:]
    client = ResponseSequence([json.dumps(decision), '{"checks":[{"index":"C2","entailed":true,"answers":true}]}'])
    selected = await select_materials(client, RetrievalContext('你去过哪些城市'), candidates,
                                      model='fake', require_evidence=True)
    assert selected.available and selected.selected == frozenset({('corpus', 'shanghai')})


@pytest.mark.parametrize('purpose', ['answer', 'past_example', 'correction', None])
async def test_corpus_use_survives_review_with_legacy_missing_purpose_compatible(purpose):
    source = '她此前说自己只是临时装作认识那位作家，并不是真的熟识。'
    proof = {'index': 'C1', 'fact': '她此前只是装作认识那位作家', 'quote': '只是临时装作认识那位作家',
             'relation': 'direct'}
    if purpose is not None:
        proof['purpose'] = purpose
    client = Client(json.dumps({'keep': ['C1'], 'evidence': [proof]}))
    selected = await select_materials(client, RetrievalContext('你之前不是认识那位作家吗'), [
        MaterialCandidate('corpus', 'writer', source)], model='fake', require_evidence=True)
    expected = purpose or 'past_example'
    assert selected.available and selected.selected == frozenset({('corpus', 'writer')})
    assert selected.evidence[('corpus', 'writer')]['purpose'] == expected
    review = json.loads(client.calls[1]['messages'][-1]['content'])
    assert review['待核对事实'][0]['purpose'] == expected
    assert selected.attempts == len(client.calls) == 2


@pytest.mark.parametrize('purpose', [None, '', 'background', 'DIRECT', True, 1, []])
async def test_invalid_explicit_corpus_purpose_cannot_authorize_evidence(purpose):
    client = Client(json.dumps({'keep': ['C1'], 'evidence': [{
        'index': 'C1', 'fact': '她曾搭夜车旅行', 'quote': '她曾搭夜车旅行',
        'relation': 'direct', 'purpose': purpose}]}))
    selected = await select_materials(client, RetrievalContext('你以前夜里旅行过吗'), [
        MaterialCandidate('corpus', 'trip', '她曾搭夜车旅行。')], model='fake', require_evidence=True)
    assert not selected.available and not selected.selected
    assert selected.attempts == len(client.calls) == 2


async def test_structured_understanding_is_shared_with_selection_and_fact_review():
    from src.plugins.chatbot.turn_understanding import TurnFocus, TurnUnderstanding, GroundedParticipant
    understanding = TurnUnderstanding(TurnFocus.CHARACTER, '角色过去的说法', '核对是否只是借口',
        ('不确认真实熟识',), ('她认识那位作家',), (GroundedParticipant('小林', '小林说'),))
    ctx = RetrievalContext('小林说你认识那位作家，这是真的？', history='角色：那只是临时借口。',
                           understanding=understanding)
    client = Client(json.dumps({'keep': ['C1'], 'evidence': [{'index': 'C1',
        'fact': '她此前说那只是借口', 'quote': '那只是借口', 'relation': 'direct', 'purpose': 'correction'}]}))
    selected = await select_materials(client, ctx, [
        MaterialCandidate('corpus', 'excuse', '她此前解释那只是借口，不是真熟识。')],
        model='fake', require_evidence=True)
    assert selected.available and selected.selected
    expected = {'focus': 'character', 'focus_text': '角色过去的说法', 'request': '核对是否只是借口',
                'exclusions': ['不确认真实熟识'], 'premises': ['她认识那位作家'],
                'third_parties': [{'name': '小林', 'evidence': '小林说'}]}
    assert json.loads(ctx.note())['understanding'] == expected
    first = json.loads(client.calls[0]['messages'][-1]['content'])
    second = json.loads(client.calls[1]['messages'][-1]['content'])
    assert first['本轮语境']['understanding'] == second['understanding'] == expected
    assert RetrievalContext('旧调用', '补全', '历史').query == '补全'
    assert RetrievalContext.from_probe('旧探测').understanding is None


def test_typed_frame_is_only_interpretation_when_old_probe_has_conflicting_actor():
    from src.plugins.chatbot.turn_understanding import TurnFocus, TurnUnderstanding, GroundedParticipant
    frame = TurnUnderstanding(TurnFocus.THIRD_PARTY, '小林', '帮用户祝小林生日快乐',
        ('不是角色本人生日',), (), (GroundedParticipant('小林', '给小林过生日'),))
    context = RetrievalContext('给小林过生日，帮我写句祝福', resolved_text='生日祝福的词面补全',
        history='用户：小林是我的朋友。', topic='旧角色生日', target='旧目标是角色',
        speech_act='旧判定向角色祝福', scene='旧场景角色生日', proposition='旧命题角色今天生日',
        pragmatic_note='旧解释应回应用户祝福', confidence=.99, entities=('小林',),
        is_group=True, addressed=False, needs=('term',), response_scope='conversation',
        response_task='旧任务给角色庆生', understanding=frame)
    note = json.loads(context.note())
    assert not {'话题', '指向对象', '言语行为', '场景', '字面命题', '辅助解释', '解释置信度'} & note.keys()
    assert '旧' not in context.note()
    assert note['understanding']['focus'] == 'third_party'
    assert note['understanding']['focus_text'] == '小林'
    assert note['原话'] == '给小林过生日，帮我写句祝福'
    assert note['指代补全'] == '生日祝福的词面补全'
    assert note['最近对话'] == '用户：小林是我的朋友。'
    assert note['实体'] == ['小林'] and note['群聊'] and not note['点名她']
    assert note['用户发言'] and note['回答范围参考'] == 'conversation'
    assert note['允许参与确认的来源'] == ['term']
    assert context.query == '生日祝福的词面补全'


def test_without_typed_frame_old_probe_note_remains_compatible():
    context = RetrievalContext('原话', '补全', '历史', topic='话题', target='对象',
        speech_act='言语', scene='场景', proposition='命题', pragmatic_note='解释', confidence=.8,
        response_task='旧任务')
    note = json.loads(context.note())
    assert {key: note[key] for key in ('话题', '指向对象', '言语行为', '场景', '字面命题', '辅助解释', '解释置信度')} == {
        '话题': '话题', '指向对象': '对象', '言语行为': '言语', '场景': '场景', '字面命题': '命题', '辅助解释': '解释', '解释置信度': .8}
    assert note['独立任务理解'] == '旧任务' and note['understanding'] is None


async def test_partial_evidence_survives_empty_repair_but_still_requires_semantic_review():
    first = {'keep': ['C1', 'C2'], 'evidence': [
        {'index': 'C1', 'fact': '她曾养猫', 'quote': '她曾养猫', 'relation': 'direct', 'purpose': 'past_example'},
        {'index': 'C2', 'fact': '她曾学钢琴', 'quote': '她曾养猫', 'relation': 'direct', 'purpose': 'answer'}]}
    client = ResponseSequence([json.dumps(first), '{"keep":[],"evidence":[]}',
        '{"checks":[{"index":"C1","entailed":true,"answers":true}]}'])
    selected = await select_materials(client, RetrievalContext('说说你小时候做过的事'), [
        MaterialCandidate('corpus', 'cat', '她曾养猫。'),
        MaterialCandidate('corpus', 'piano', '她曾学钢琴。')], model='fake', require_evidence=True)
    assert selected.available and selected.selected == frozenset({('corpus', 'cat')})
    assert selected.evidence[('corpus', 'cat')]['fact'] == '她曾养猫'
    assert selected.attempts == len(client.calls) == 3
    review = json.loads(client.calls[2]['messages'][-1]['content'])
    assert [row['index'] for row in review['待核对事实']] == ['C1']


async def test_repair_merges_new_evidence_under_original_limit_without_rewriting_retained_proof():
    first = {'keep': ['C1', 'C2'], 'evidence': [
        {'index': 'C1', 'fact': '她曾养猫', 'quote': '她曾养猫', 'relation': 'direct'},
        {'index': 'C2', 'fact': '她曾学钢琴', 'quote': '她曾养猫', 'relation': 'direct'}]}
    repaired = {'keep': ['C1', 'C2', 'C3'], 'evidence': [
        {'index': 'C1', 'fact': '她也曾养狗', 'quote': '她也曾养狗', 'relation': 'direct'},
        {'index': 'C2', 'fact': '她曾学钢琴', 'quote': '她曾学钢琴', 'relation': 'direct'},
        {'index': 'C3', 'fact': '她去过北京', 'quote': '她去过北京', 'relation': 'direct'}]}
    client = ResponseSequence([json.dumps(first), json.dumps(repaired),
        '{"checks":[{"index":"C1","entailed":true,"answers":true},{"index":"C2","entailed":true,"answers":true}]}'])
    selected = await select_materials(client, RetrievalContext('说说你过去做过的事'), [
        MaterialCandidate('corpus', 'pets', '她曾养猫。她也曾养狗。'),
        MaterialCandidate('corpus', 'piano', '她曾学钢琴。'),
        MaterialCandidate('corpus', 'travel', '她去过北京。')], model='fake', require_evidence=True)
    assert selected.available and selected.selected == frozenset({('corpus', 'pets'), ('corpus', 'piano')})
    assert selected.evidence[('corpus', 'pets')]['fact'] == '她曾养猫'
    assert selected.evidence[('corpus', 'pets')]['quote'] == '她曾养猫'
    assert selected.attempts == len(client.calls) == 3
    review = json.loads(client.calls[2]['messages'][-1]['content'])
    assert [row['index'] for row in review['待核对事实']] == ['C1', 'C2']


async def test_retained_genuine_quote_is_not_authorization_when_fact_review_rejects_it():
    first = {'keep': ['C1', 'C2'], 'evidence': [
        {'index': 'C1', 'fact': '她从未独自旅行', 'quote': '她曾与朋友旅行', 'relation': 'direct'},
        {'index': 'C2', 'fact': '她曾养猫', 'quote': '她曾与朋友旅行', 'relation': 'direct'}]}
    client = ResponseSequence([json.dumps(first), '{"keep":[],"evidence":[]}',
        '{"checks":[{"index":"C1","entailed":false,"answers":true}]}'])
    selected = await select_materials(client, RetrievalContext('你自己旅行过吗'), [
        MaterialCandidate('corpus', 'travel', '她曾与朋友旅行。'),
        MaterialCandidate('corpus', 'cat', '她曾养猫。')], model='fake', require_evidence=True)
    assert selected.available and not selected.selected and not selected.evidence
    assert selected.verification == {('corpus', 'travel'): {'entailed': False, 'answers': True}}
    assert selected.attempts == len(client.calls) == 3


@pytest.mark.parametrize('repair', ['{"keep":[]', '{"keep":"1"}',
                                   '{"keep":[],"evidence":{}}', RuntimeError('HTTP failed')])
async def test_invalid_repair_or_http_error_closes_even_valid_retained_evidence(repair):
    first = {'keep': ['C1', 'C2'], 'evidence': [
        {'index': 'C1', 'fact': '她曾养猫', 'quote': '她曾养猫', 'relation': 'direct'},
        {'index': 'C2', 'fact': '她曾学钢琴', 'quote': '别处的原文', 'relation': 'direct'}]}
    client = ResponseSequence([json.dumps(first), repair])
    selected = await select_materials(client, RetrievalContext('说说以前的事'), [
        MaterialCandidate('corpus', 'cat', '她曾养猫。'),
        MaterialCandidate('corpus', 'piano', '她曾学钢琴。')], model='fake', require_evidence=True)
    assert not selected.available and not selected.selected and not selected.evidence
    assert selected.attempts == len(client.calls) == 2


@pytest.mark.parametrize('invalid', ['duplicate', 'unlocatable', 'non_object'])
async def test_globally_ambiguous_rows_never_create_stash_from_a_good_neighbor(invalid):
    first = {'keep': ['C1', 'C2'], 'evidence': [
        {'index': 'C1', 'fact': '她曾养猫', 'quote': '她曾养猫', 'relation': 'direct'},
        {'index': 'C2', 'fact': '她曾学钢琴', 'quote': '她曾学钢琴', 'relation': 'direct'}]}
    if invalid == 'duplicate':
        first['evidence'].append({'index': 'C2', 'fact': '她没学过钢琴', 'quote': '她曾学钢琴', 'relation': 'direct'})
    elif invalid == 'unlocatable':
        first['evidence'].append({'index': True, 'fact': '未知', 'quote': '未知', 'relation': 'direct'})
    else:
        first['evidence'].append('not an evidence object')
    client = ResponseSequence([json.dumps(first), '{"keep":[],"evidence":[]}'])
    selected = await select_materials(client, RetrievalContext('说说以前的事'), [
        MaterialCandidate('corpus', 'cat', '她曾养猫。'),
        MaterialCandidate('corpus', 'piano', '她曾学钢琴。')], model='fake', require_evidence=True)
    assert selected.available and not selected.selected and not selected.evidence
    assert selected.attempts == len(client.calls) == 2


async def test_unparseable_top_level_cannot_salvage_an_inner_fact_or_add_review_call():
    client = ResponseSequence(['{"keep":["C1"],"evidence":[{"index":"C1"}', '{"keep":[]}'])
    selected = await select_materials(client, RetrievalContext('你养过猫吗'), [
        MaterialCandidate('corpus', 'cat', '她曾养猫。')], model='fake', require_evidence=True)
    assert selected.available and not selected.selected and selected.attempts == len(client.calls) == 2


async def test_partial_stash_uses_first_proof_when_candidate_key_repeats():
    first = {'keep': ['C1', 'C2'], 'evidence': [
        {'index': 'C1', 'fact': '她曾养猫', 'quote': '她曾养猫', 'relation': 'direct'},
        {'index': 'C2', 'fact': '她曾学钢琴', 'quote': '别处原文', 'relation': 'direct'}]}
    client = ResponseSequence([json.dumps(first), '{"keep":[]}',
        '{"checks":[{"index":"C1","entailed":true,"answers":true}]}'])
    selected = await select_materials(client, RetrievalContext('说说以前的事'), [
        MaterialCandidate('corpus', 'pets', '她曾养猫。'),
        MaterialCandidate('corpus', 'pets', '她曾养狗。'),
        MaterialCandidate('corpus', 'piano', '她曾学钢琴。')], model='fake', require_evidence=True)
    assert selected.available and selected.evidence[('corpus', 'pets')]['quote'] == '她曾养猫'
