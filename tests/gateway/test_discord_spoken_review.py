import asyncio
import struct
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent.redact_phone_policy import redact_for_chat_egress
from hermes_constants import get_hermes_home
from run_agent import AIAgent
from plugins.platforms.discord.adapter import _voice_mixer_module
from plugins.platforms.discord.voice.spoken_turn import SpokenTurn
from tests.gateway.test_discord_committed_playout import HEAD, TAIL, FINAL, setup
from tests.waiting import async_wait_until

FAKE_KEY = 'sk-proj-' + 'aBcDeFgHiJkLmNoPqRsTuVwXyZaBcDeFgHiJkLmNoPqRsTuVwXyZ'

def make(setup):
    adapter, peer, event = setup()
    vm = _voice_mixer_module()
    child = vm.CommittedSpeechChild(gain=1)
    speech = SpokenTurn(adapter, 1, event, adapter._chained_playout_guard(1, event, lambda: True), child)
    return adapter, peer, event, vm, child, speech


@pytest.mark.asyncio
@pytest.mark.parametrize('lane', ['delta', 'commentary'])
async def test_no_secret_reaches_synth(setup, lane):
    adapter, _, _, vm, child, speech = make(setup)
    (get_hermes_home() / 'config.yaml').write_text('security:\n  redact_secrets: false\n')
    requests = []
    async def synth(text, *_):
        requests.append(text)
        return struct.pack('<h', 2000) * (vm.FRAME_SIZE // 2)
    adapter._synthesize_committed_pcm = synth
    fake = FAKE_KEY
    text = f'The API key is {fake} and should remain private.'
    assert fake not in redact_for_chat_egress(text)
    assert fake in adapter.prepare_tts_text(text), 'control: identifier pruning is not secret redaction'
    agent = AIAgent.__new__(AIAgent)
    agent.stream_delta_callback = lambda _: None
    agent._stream_callback = None
    agent.spoken_delta_callback = speech.on_delta
    agent.interim_assistant_callback = lambda text, **kw: speech.on_commentary(text)
    try:
        if lane == 'delta':
            cut = text.index(fake) + len(fake) // 2
            agent._fire_stream_delta(text[:cut])
            await asyncio.sleep(0)
            assert not requests
            agent._fire_stream_delta(text[cut:] + ' ')
        else:
            agent._emit_interim_assistant_message({'role': 'assistant', 'content': text})
        for _ in range(50):
            if requests:
                break
            await asyncio.sleep(0.001)
        assert requests, 'control: ensure the model sentence reaches the speech lane'
        assert all(fake not in item for item in requests), 'known synthetic secret reaches synthesis before chat-egress scrub'
    finally:
        await speech.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('egress', ['adapter', 'gateway'])
async def test_pre_packet_fallback_scrubs_without_rewriting_final_text(setup, monkeypatch, egress):
    from gateway.run_voice import GatewayVoiceMixin
    adapter, peer, event = setup()
    adapter._voice_fx_cfg['spoken_turn_streaming'] = True
    reply = f'{HEAD} The synthetic key is {FAKE_KEY} and should remain private.'
    adapter._message_handler = AsyncMock(return_value=reply)
    adapter._synthesize_committed_pcm = AsyncMock(side_effect=RuntimeError('synthetic provider failure'))
    requests = []
    async def batch(text, *_):
        requests.append(text)
        return [], None
    def batch_tool(*, text, output_path):
        requests.append(text)
        return '{"success":false,"error":"synthetic provider failure"}'

    peer.tick()
    try:
        if egress == 'adapter':
            adapter._synthesize_auto_tts = batch
            await asyncio.wait_for(adapter._process_message_in_task(event, 'test'), 4)
            assert adapter._send_final_text.await_args.args[2] == reply
        else:
            monkeypatch.setattr('tools.tts_tool.text_to_speech_tool', batch_tool)
            runner = SimpleNamespace(
                _delivery_adapter_for=lambda _: adapter, _voice_call_guild_for=lambda *_: 1,
                _voice_event_is_current=lambda *_: True, _reply_will_be_spoken=lambda *_: True,
            )
            await asyncio.wait_for(GatewayVoiceMixin._send_voice_reply(runner, event, reply), 4)
    finally:
        peer.stop()
    adapter._synthesize_committed_pcm.assert_awaited_once()
    assert len(requests) == 1 and FAKE_KEY not in requests[0]
    assert peer.receiver._pause_depth == 0


@pytest.mark.asyncio
@pytest.mark.parametrize('lane', ['delta', 'commentary'])
async def test_partial_credential_is_not_a_spoken_sentence(setup, lane):
    adapter, _, _, _, _, speech = make(setup)
    requests = []

    async def synth(text, *_):
        requests.append(text)
        return b''

    adapter._synthesize_committed_pcm = synth
    try:
        candidate = 'The reported prefix is mfa.'
        if lane == 'delta':
            speech.on_delta(candidate)
            speech.on_delta(' ')
        else:
            speech.on_commentary(candidate)
        await asyncio.sleep(0)  # process callbacks before closing the producer
        if speech.task:
            await speech.finish({'final_response': candidate, 'completed': True})
        assert not requests
    finally:
        await speech.close()


@pytest.mark.asyncio
async def test_committed_markdown_tail_still_spoken(setup):
    adapter, peer, event, vm, child, speech = make(setup)
    requests = []
    async def synth(text, *_):
        requests.append(text)
        return struct.pack('<h', 2000) * (vm.FRAME_SIZE // 2)
    adapter._synthesize_committed_pcm = synth
    tail = 'To continue, use `git status` and review the result.'
    try:
        speech.on_delta(HEAD + ' ')
        await async_wait_until(lambda: child.buffered_bytes > 0)
        peer.tick()
        assert child.played
        await speech.finish({'final_response': f'{HEAD} {tail}', 'completed': True})
        assert event._spoken_turn_handled
        assert requests == [HEAD, adapter.prepare_tts_text(tail)]
    finally:
        peer.stop()
        await speech.close()


@pytest.mark.asyncio
async def test_long_successful_tail_is_not_cancelled(setup, monkeypatch):
    adapter, peer, event, vm, child, speech = make(setup)
    async def synth(text, *_):
        return struct.pack('<h', 2000) * (vm.FRAME_SIZE // 2) * (1 if text == HEAD else 550)
    adapter._synthesize_committed_pcm = synth
    try:
        speech.on_delta(HEAD + ' ')
        await async_wait_until(lambda: child.buffered_bytes > 0)
        peer.tick()
        assert child.played
        started = time.monotonic()
        await speech.finish({'final_response': FINAL, 'completed': True})
        assert event._spoken_turn_handled
        assert len(peer.frames) == 551, (len(peer.frames), time.monotonic() - started)
    finally:
        peer.stop()
        await speech.close()


@pytest.mark.asyncio
async def test_stream_failure_during_encode_drops_frame(setup):
    from discord import VoiceClient
    from discord.voice_state import VoiceConnectionState
    adapter, peer, _, vm, child, speech = make(setup)
    sent = []
    vc = object.__new__(vm.fenced_playout.FencedVoiceClient)
    assert isinstance(vc, VoiceClient)
    vc.sequence = vc.timestamp = vc._incr_nonce = 0
    vc._connection = SimpleNamespace(
        socket=SimpleNamespace(sendall=sent.append), dave_session=None, ssrc=123,
        secret_key=bytes(32), mode='aead_xchacha20_poly1305_rtpsize',
    )
    vc._connection.send_packet = lambda packet: VoiceConnectionState.send_packet(vc._connection, packet)
    vc.send_audio_packet(b'control-opus', encode=False)
    assert len(sent) == 1
    async def synth(*_):
        return struct.pack('<h', 2000) * (vm.FRAME_SIZE // 2)
    adapter._synthesize_committed_pcm = synth
    try:
        speech.on_delta(HEAD + ' ')
        await async_wait_until(lambda: child.buffered_bytes > 0)
        frame = peer.source.read()
        assert frame.on_send is not None
        def encode(*_):
            worker = threading.Thread(target=speech.on_stream_failure)
            worker.start()
            worker.join()
            return b'synthetic-opus'
        frame.fence.encoder = SimpleNamespace(encode=encode, SAMPLES_PER_FRAME=960)
        await vc._send_fenced(frame, time.monotonic() + 5)
        await asyncio.sleep(0)
        assert speech.stream_failed
        assert len(sent) == 1, 'failed attempt reached the SDK socket'
        assert vc.sequence == 1
        assert not child.played
    finally:
        await speech.close()


@pytest.mark.asyncio
@pytest.mark.parametrize('commentary', [HEAD, f'{HEAD} I will check the result.'])
@pytest.mark.parametrize('boundary', [True, False])
async def test_pretool_commentary_repeated_in_streamed_final(setup, commentary, boundary):
    adapter, peer, event, vm, child, speech = make(setup)
    requests = []
    async def synth(text, *_):
        requests.append(text)
        return struct.pack('<h', 2000) * (vm.FRAME_SIZE // 2)
    adapter._synthesize_committed_pcm = synth
    try:
        speech.on_commentary(commentary)
        if boundary:
            speech.on_delta(None)  # stock callback at tool dispatch
        await async_wait_until(lambda: child.buffered_bytes > 0)
        peer.tick()
        speech.on_delta(FINAL)  # model repeats commentary then appends actual reply
        await asyncio.sleep(0)
        await speech.finish({'final_response': FINAL, 'completed': True})
        assert event._spoken_turn_handled
        assert requests == [commentary, TAIL]
    finally:
        peer.stop()
        await speech.close()


@pytest.mark.asyncio
async def test_durable_adopter_does_not_replay_spoken_reply(setup):
    from dataclasses import replace
    from gateway.session_ingress import _hand_over_turn_marker
    adapter, peer, executed, vm, child, speech = make(setup)
    adopter = replace(executed)  # input waiter and restored execution have distinct event objects
    authority = SimpleNamespace(marker_adopters={'admitted': adopter})
    requests = []
    async def synth(text, *_):
        requests.append(text)
        return struct.pack('<h', 2000) * (vm.FRAME_SIZE // 2)
    async def handle(event):
        assert event is adopter
        await _hand_over_turn_marker(authority, 'admitted', executed)
        return FINAL
    adapter._synthesize_committed_pcm = synth
    adapter._message_handler = handle
    try:
        speech.on_delta(HEAD + ' ')
        await async_wait_until(lambda: child.buffered_bytes > 0)
        peer.tick()
        await speech.finish({'final_response': FINAL, 'completed': True})
        assert executed._spoken_turn_handled
        assert requests == [HEAD, TAIL]
        await adapter._process_message_in_task(adopter, 'test')
        adapter._send_final_text.assert_awaited_once()
        assert requests == [HEAD, TAIL]
    finally:
        peer.stop()
        await speech.close()


@pytest.mark.asyncio
async def test_native_authority_restores_then_delivers_without_replaying(setup, tmp_path, monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    from gateway.session_ingress import admit_message
    from persistence_assembly import close_stores_under

    adapter, peer, opener = setup()
    opener.source.user_id = '12345'
    opener.message_id = 'native-spoken-regression'
    monkeypatch.setenv('DISCORD_ALLOWED_USERS', '12345')
    runner = GatewayRunner(GatewayConfig(sessions_dir=tmp_path / 'sessions'))
    runner.adapters = {opener.source.platform: adapter}
    authority = await initialize_session_authority(runner, profile_id='default', instance_id='spoken-test')
    # The normal BasePlatformAdapter lifecycle sets marker adoption and delivers
    # the native waiter's response. Only model output and the Discord I/O are fake.
    adapter.gateway_runner = runner
    adapter._message_handler = lambda event: admit_message(authority, event)
    vm = _voice_mixer_module()
    requests, executed_events = [], []

    async def synth(text, *_):
        requests.append(text)
        return struct.pack('<h', 2000) * (vm.FRAME_SIZE // 2)

    async def run_model(restored):
        executed_events.append(restored)
        assert restored is not opener
        assert restored._restored_native_input
        assert restored._voice_call_generation == opener._voice_call_generation
        child = vm.CommittedSpeechChild(gain=1)
        speech = SpokenTurn(adapter, 1, restored, adapter._chained_playout_guard(1, restored, lambda: True), child)
        try:
            speech.on_delta(HEAD + ' ')
            await async_wait_until(lambda: child.buffered_bytes > 0)
            peer.tick()
            await speech.finish({'final_response': FINAL, 'completed': True})
            assert restored._spoken_turn_handled
            return FINAL
        finally:
            await speech.close()

    adapter._synthesize_committed_pcm = synth
    monkeypatch.setattr(runner, '_handle_message', run_model)
    try:
        await asyncio.wait_for(adapter._process_message_in_task(opener, 'test'), 8)
        assert len(executed_events) == 1
        assert adapter._send_final_text.await_args.args[2] == FINAL
        adapter._send_final_text.assert_awaited_once()
        assert requests == [HEAD, TAIL]
    finally:
        peer.stop()
        close_stores_under(authority.persistence.scope.profile_dir)
