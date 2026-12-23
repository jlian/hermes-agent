"""Tomahawk review forks must not replace the foreground slot's cache."""

from types import SimpleNamespace

from agent import chat_completion_helpers as chat
from agent import opencode_affinity as affinity


TOMAHAWK = 'https://llm.tomahawk.jlian.co/v1'


def _build(monkeypatch, *, origin=None, base_url=TOMAHAWK, model='glimmer-local',
           provider='custom', session_id='parent', mode='chat_completions', headers=None):
    agent = SimpleNamespace(provider=provider, base_url=base_url, model=model,
                            session_id=session_id, api_mode=mode, _turn_origin=origin)
    monkeypatch.setattr(affinity, 'resolve_affinity_key', lambda session_id: session_id or '')
    monkeypatch.setattr(affinity, 'opencode_session_headers', lambda *args: {})
    monkeypatch.setattr(affinity, 'custom_provider_session_affinity_headers', lambda *args: {})
    monkeypatch.setattr(chat, '_build_api_kwargs_for_mode',
                        lambda _a, messages, tools: {'messages': messages, 'extra_headers': dict(headers or {})})
    return chat.build_api_kwargs(agent, [{'role': 'user', 'content': 'Fixture'}])


def test_review_uses_separate_stable_affinity_without_changing_request_body(monkeypatch):
    parent = _build(monkeypatch)
    review = _build(monkeypatch, origin='background_review')
    ret = _build(monkeypatch, provider='tomahawk')
    assert parent['messages'] == review['messages'] == ret['messages']
    header = 'x-session-affinity'
    assert parent['extra_headers'][header] == ret['extra_headers'][header]
    assert parent['extra_headers'][header] != review['extra_headers'][header]
    assert review == _build(monkeypatch, origin='background_review')
    assert parent['extra_headers'][header] != _build(monkeypatch, session_id='other')['extra_headers'][header]


def test_affinity_does_not_apply_to_other_routes_or_unknown_sessions(monkeypatch):
    for options in ({'base_url': 'https://elsewhere.test/v1'}, {'model': 'different'},
                    {'provider': 'copilot'}, {'session_id': None}, {'mode': 'codex_responses'}):
        assert _build(monkeypatch, **options)['extra_headers'] == {}


def test_side_question_can_reuse_prefix_without_claiming_foreground_affinity(monkeypatch):
    assert _build(monkeypatch, origin='side_question')['extra_headers'] == {}
    assert _build(monkeypatch)['extra_headers']['x-session-affinity']


def test_tomahawk_auxiliary_affinity_is_scoped_by_task_and_session(monkeypatch):
    from agent.auxiliary_client import _build_call_kwargs

    def aux(task, session='parent', base_url=TOMAHAWK, model='glimmer-local'):
        monkeypatch.setattr(affinity, 'resolve_affinity_key', lambda _: session)
        return _build_call_kwargs('custom', model, [{'role': 'user', 'content': 'Fixture'}],
                                  base_url=base_url, task=task).get('extra_headers', {})

    header = 'x-session-affinity'
    assert aux('title_generation')[header] == aux('title_generation', 'other')[header] == 'hermes-title'
    assert aux('compression')[header] == 'hermes-compaction:parent'
    assert aux('compression', 'other')[header] == 'hermes-compaction:other'
    assert aux('compression', '')[header] == 'hermes-compaction'
    assert header not in aux('vision')
    assert header not in aux('compression', base_url='https://elsewhere.test/v1')
    assert header not in aux('title_generation', model='different')


def test_explicit_header_wins_case_insensitively(monkeypatch):
    headers = {'X-Session-Affinity': 'caller', 'X-Other': 'keep'}
    assert _build(monkeypatch, origin='background_review', headers=headers)['extra_headers'] == headers
