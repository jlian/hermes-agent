"""Synthetic release blockers for the full early-reply patch."""
import asyncio
import string
import struct
import threading
from types import SimpleNamespace

import pytest

from agent.redact_vault_values import clear_vault_redaction_values, register_vault_redaction_value
from plugins.platforms.discord.adapter import _voice_mixer_module
from plugins.platforms.discord.voice.spoken_turn import SpokenTurn
from tests.gateway.test_discord_committed_playout import HEAD, TAIL, setup
from tests.waiting import async_wait_until


def make(setup):
    adapter, peer, event = setup()
    vm = _voice_mixer_module()
    child = vm.CommittedSpeechChild(gain=1)
    speech = SpokenTurn(adapter, 1, event, adapter._chained_playout_guard(1, event, lambda: True), child)
    return adapter, peer, event, vm, child, speech


@pytest.mark.asyncio
@pytest.mark.parametrize('joiner', [' ', '  ', '&#32; ', '\n'])
@pytest.mark.parametrize('registry', ['vault', 'source'])
async def test_no_registered_prefix_before_synthetic_secret_continues(setup, joiner, registry):
    from agent.redact_secret_sources import publish_secret_source_values
    from gateway.stream_consumer_redact import redact_to_fixpoint
    from hermes_constants import get_hermes_home

    adapter, peer, _, vm, child, speech = make(setup)
    prefix = 'cranberry orchestra.'
    secret = prefix + ' velvet umbrella'
    if registry == 'vault':
        register_vault_redaction_value(secret)
    else:
        publish_secret_source_values(get_hermes_home(), {'FIXTURE_PASSWORD': secret}, origin='spoken-test')
    assert secret not in redact_to_fixpoint(secret)
    requests = []
    async def synth(text, *_):
        requests.append(text)
        return struct.pack('<h', 2000) * (vm.FRAME_SIZE // 2)
    adapter._synthesize_committed_pcm = synth
    try:
        speech.on_delta('The sample value is ' + prefix + ' ')
        await asyncio.sleep(.05)
        assert not requests
        speech.on_delta(joiner + 'velvet umbrella. ')
        await asyncio.sleep(.05)
        assert not any(prefix in text for text in requests)
    finally:
        clear_vault_redaction_values()
        publish_secret_source_values(get_hermes_home(), {}, origin='spoken-test')
        await speech.close()
        peer.stop()


@pytest.mark.asyncio
async def test_safe_opener_and_split_valid_committed_tail_all_drain(setup):
    adapter, peer, event, vm, child, speech = make(setup)
    requests = []
    async def synth(text, *_):
        requests.append(text)
        return struct.pack('<h', 1000 + len(requests) * 500) * (vm.FRAME_SIZE // 2) + struct.pack('<h', 3000) * 8
    adapter._synthesize_committed_pcm = synth
    tail = 'These are ordinary sentences in the report. ' * 60 + 'This last sentence must be heard.'
    try:
        speech.on_delta(HEAD + ' ')
        await async_wait_until(lambda: child.buffered_bytes > 0)
        peer.tick()
        assert requests == [HEAD] and child.played
        await speech.finish({'final_response': f'{HEAD} {tail}', 'completed': True})
        assert event._spoken_turn_handled
        assert ' '.join(requests[1:]) == tail
        assert all(len(text) <= 2000 for text in requests)
        assert len(peer.frames) == 2 * len(requests), 'last partial frame of each clip must drain'
    finally:
        peer.stop()
        await speech.close()


@pytest.mark.asyncio
async def test_receiver_resumes_during_idle_tool_gap_with_open_speech_queue(setup):
    adapter, peer, _, vm, child, speech = make(setup)
    async def synth(*_):
        return struct.pack('<h', 2000) * (vm.FRAME_SIZE // 2)
    adapter._synthesize_committed_pcm = synth
    try:
        speech.on_commentary(HEAD)
        await async_wait_until(lambda: child.buffered_bytes > 0)
        peer.tick()
        await asyncio.wait_for(peer.audible.wait(), 2)
        await asyncio.sleep(.10)
        assert len(peer.frames) == 1 and child.buffered_bytes == 0
        assert speech.task is not None and not speech.task.done()
        assert not peer.receiver._paused
        await speech.finish({'final_response': TAIL, 'completed': True})
        assert len(peer.frames) == 2 and not peer.receiver._paused
    finally:
        await speech.close()
        peer.stop()


def test_normalized_payload_is_scrubbed_at_actual_kokoro_http_boundary(monkeypatch, tmp_path):
    import io
    import json
    import wave

    import httpx
    from openai import OpenAI
    from speech.synthesis import openai_compatible
    from tools import tts_tool
    from plugins.platforms.discord.voice.spoken_turn import scrub_spoken_text, speech_payload
    synthetic = 'sk-proj-' + string.ascii_letters
    encoded = synthetic.replace('-', '&#45;', 1)
    raw = f'The sample was {encoded} today.'
    assert encoded in (scrub_spoken_text(raw) or '')
    requests = []
    out = io.BytesIO()
    with wave.open(out, 'wb') as wav:
        wav.setparams((1, 2, 24000, 0, 'NONE', 'not compressed'))
        wav.writeframes(b'\x01\x01' * 480)

    def request(req):
        assert req.url.path == '/v1/audio/speech'
        body = json.loads(req.content)
        assert body['model'] == 'kokoro'
        requests.append(body['input'])
        return httpx.Response(200, headers={'content-type': 'audio/wav'}, content=out.getvalue())

    monkeypatch.setattr(openai_compatible, '_resolve_openai_audio_client_config',
                        lambda: ('synthetic', 'https://kokoro.example/v1', False))
    monkeypatch.setattr(tts_tool, '_load_tts_config', lambda: {'provider': 'openai', 'openai': {'model': 'kokoro'}})
    monkeypatch.setattr(tts_tool, '_import_openai_client', lambda: lambda **kwargs: OpenAI(
        **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(request))))
    payload = speech_payload(raw)
    assert payload is not None
    result = tts_tool.text_to_speech_tool(payload, output_path=str(tmp_path / 'synthetic.wav'))
    assert json.loads(result)['success'], result
    assert requests and all(synthetic not in part for part in requests)

    # A whole registered multi-word value only appears after whitespace cleanup.
    # Force a provider cap that would split it if segmentation happened first.
    register_vault_redaction_value('cranberry orchestra. velvet umbrella')
    try:
        monkeypatch.setattr(tts_tool, '_resolve_max_text_length', lambda *_: 22)
        requests.clear()
        payload = speech_payload('Sample: cranberry orchestra.\tvelvet umbrella. End of example.')
        assert payload is not None
        result = tts_tool.text_to_speech_tool(payload, output_path=str(tmp_path / 'multi.wav'))
        assert json.loads(result)['success'], result
        assert requests and not any('cranberry' in part or 'umbrella' in part for part in requests)
    finally:
        clear_vault_redaction_values()


@pytest.mark.asyncio
async def test_codex_retry_never_synthesizes_first_attempt(setup, monkeypatch):
    import httpx
    from agent.codex_runtime import run_codex_stream
    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext
    from tests.agent.test_run_agent_codex_responses import _build_agent, _codex_request_kwargs, _FakeCreateStream

    adapter, peer, event, vm, _, speech = make(setup)
    ctx = TurnContext(source=event.source, user_config={}, resolve_display_setting=lambda *_: False)
    ctx.spoken_turn = speech
    ctx._hooks_ref = SimpleNamespace(loaded_hooks=False)
    runner = SimpleNamespace(_consume_pending_turn_sidecar_notes=lambda *_: (),
                             _reply_will_be_spoken=lambda *_: True)
    turn = TurnRunner(runner, ctx)
    monkeypatch.setattr(turn, '_attach_session_title_callback', lambda *_: None)
    monkeypatch.setattr(turn, '_make_bg_review_callbacks', lambda: (None, None))
    agent = _build_agent(monkeypatch)
    turn._wire_turn_agent_callbacks(agent, {}, {}, lambda *_: None, None, False)
    monkeypatch.setattr('agent.retry_utils.jittered_backoff', lambda *_a, **_k: 0)

    requests = []
    async def synth(text, *_):
        requests.append(text)
        return struct.pack('<h', 2000) * (vm.FRAME_SIZE // 2)
    adapter._synthesize_committed_pcm = synth
    peer.tick()

    release_retry, retry_entered = threading.Event(), threading.Event()
    class FirstStream:
        def __iter__(self):
            yield SimpleNamespace(type='response.output_text.delta', delta=HEAD + ' ')
            raise httpx.ReadError('synthetic midstream drop')

        def close(self):
            pass

    calls = []
    def create(**_kwargs):
        calls.append(1)
        if len(calls) == 1:
            return FirstStream()
        retry_entered.set()
        assert release_retry.wait(5)
        return _FakeCreateStream([
            SimpleNamespace(type='response.output_text.delta', delta=TAIL),
            SimpleNamespace(type='response.completed', response=SimpleNamespace(status='completed', id='fake')),
        ])
    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    task = asyncio.create_task(asyncio.to_thread(run_codex_stream, agent, _codex_request_kwargs(), client=client))
    try:
        assert await asyncio.to_thread(retry_entered.wait, 4)
        await asyncio.sleep(.1)
        assert requests == []
        release_retry.set()
        assert (await task).status == 'completed'
        await speech.finish({'final_response': TAIL, 'completed': True})
        assert not event._spoken_turn_handled
    finally:
        release_retry.set()
        await asyncio.gather(task, return_exceptions=True)
        await speech.close()
        peer.stop()
