"""Synthetic Discord capture against a real loopback Foundry WebSocket."""

import asyncio
import base64
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from websockets.asyncio.server import serve

from plugins.platforms.discord.voice import azure_gpt_live
from plugins.platforms.discord.voice_mixer import VoiceMixer
from tests.plugins.test_discord_nemotron_input import capture, frames
from tests.waiting import async_wait_until


@asynccontextmanager
async def standby_call(capture, monkeypatch, tmp_path, *, initially_muted=True):
    adapter, receiver, _, _, _, _ = capture
    vc = adapter._voice_clients[7]
    caller = SimpleNamespace(id=42, bot=False)
    state = SimpleNamespace(self_mute=initially_muted, mute=False, channel=vc.channel)
    vc.channel.members = [caller]
    vc.channel.voice_states = {42: state}
    adapter.config = SimpleNamespace(extra={'azure_gpt_live': {'standby': True}})
    adapter._voice_reply_mutes = {}
    permissions = SimpleNamespace(view_channel=True, read_message_history=True, send_messages=True)
    guild = SimpleNamespace(id=7, me=SimpleNamespace(id=99), get_member=lambda uid: caller if uid == 42 else None)
    vc.channel.guild = guild
    history_text = ['Original bound-thread message.']
    notices = asyncio.Queue()

    async def history(**_):
        yield SimpleNamespace(author=caller, content=history_text[0], is_system=lambda: False,
                              webhook_id=None, interaction_metadata=None, components=[])

    async def send_notice(text, **kwargs):
        assert kwargs['silent']
        await notices.put(text)
        return SimpleNamespace(id=100)

    thread = SimpleNamespace(id=8, guild=guild, permissions_for=lambda _: permissions,
                             history=history, send=send_notice)
    adapter._client = SimpleNamespace(user=guild.me, get_channel=lambda cid: thread if cid == 8 else None,
                                      get_guild=lambda gid: guild if gid == 7 else None)
    monkeypatch.setattr(azure_gpt_live.idle, 'IDLE_SECONDS', .3)
    monkeypatch.setattr(azure_gpt_live.idle, 'IDLE_WARNING_SECONDS', .1)
    monkeypatch.setattr('speech.voice.live_policy.voice_section', dict)
    monkeypatch.setattr('hermes_constants.get_hermes_home', lambda: tmp_path)
    sessions, closed, mic = asyncio.Queue(), asyncio.Queue(), asyncio.Queue()
    commentary = asyncio.Queue()
    initial_audio_started = asyncio.Event()
    audio_started = asyncio.Event()
    resume_start = asyncio.Event()
    session_count = 0

    async def peer(ws):
        nonlocal session_count
        start = json.loads(await ws.recv())
        session_count += 1
        await sessions.put((ws, start))
        if session_count > 1:
            await resume_start.wait()
        await ws.send(json.dumps({'type': 'session.started'}))
        async for message in ws:
            event = json.loads(message)
            if event['type'] == 'session.commentary.append':
                await commentary.put(event)
            if event['type'] == 'session.input_audio.append':
                pcm = base64.b64decode(event['audio'])
                if any(pcm):
                    await mic.put((ws, pcm))
                (audio_started if session_count > 1 else initial_audio_started).set()
            if event['type'] == 'session.close':
                await ws.send(json.dumps({'type': 'session.closed'}))
                await closed.put(ws)
                return

    async with serve(peer, '127.0.0.1', 0) as server:
        url = f'ws://127.0.0.1:{next(iter(server.sockets)).getsockname()[1]}'
        bridge = azure_gpt_live.FoundryInput(adapter, 7, receiver, 42, url=url, deployment='synthetic')
        mixer = VoiceMixer()
        adapter._voice_mixers = {7: mixer}
        bridge.enable_capture()
        await bridge.begin(mixer, 'synthetic')
        try:
            yield SimpleNamespace(adapter=adapter, vc=vc, state=state, bridge=bridge, sessions=sessions,
                                  closed=closed, history_text=history_text, mic=mic, resume_start=resume_start,
                                  mixer=mixer, notices=notices, audio_started=audio_started,
                                  commentary=commentary, initial_audio_started=initial_audio_started)
        finally:
            resume_start.set()
            await bridge.close()
            mixer.cleanup()


def seed_text(start):
    return [item['content'][0]['text'] for item in start['session']['input'] if item['role'] != 'developer']


def greets(start):
    return [item['role'] for item in start['session']['input']][-1:] == ['developer']


@pytest.mark.asyncio
async def test_standby_closes_provider_and_unmute_reseeds_same_call(capture, monkeypatch, tmp_path):
    async with standby_call(capture, monkeypatch, tmp_path) as call, asyncio.timeout(3):
        first, start = await call.sessions.get()
        assert seed_text(start) == ['Original bound-thread message.'] and greets(start)
        generation = call.adapter.voice_call_generation(7)
        assert await call.closed.get() is first
        await first.wait_closed()
        call.history_text[0] = 'New bound-thread message while asleep.'
        call.state.self_mute = False
        second, start = await call.sessions.get()
        assert second is not first
        assert seed_text(start) == ['New bound-thread message while asleep.']
        assert not greets(start), 'a standby wake answers the caller instead of greeting'
        assert call.adapter._voice_clients[7] is call.vc
        assert call.adapter.voice_call_generation(7) == generation
        assert not call.bridge.ended


@pytest.mark.asyncio
async def test_standby_speech_preserves_authorized_onset_during_handshake(capture, monkeypatch, tmp_path):
    _, _, _, push, _, _ = capture
    async with standby_call(capture, monkeypatch, tmp_path, initially_muted=False) as call, asyncio.timeout(4):
        first, _ = await call.sessions.get()
        assert await call.closed.get() is first
        await first.wait_closed()

        onset, continuation = frames(5), frames(4, 5)
        push(frames(5, 15), uid=43)  # Known SSRC, never the authorized caller.
        push(onset, map_packet_ssrc=False)  # No speaking association yet: must not guess.
        push([bytes(3840)] * 45)  # Even more than the wake cap of exact authorized silence.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + .10
        await async_wait_until(lambda: loop.time() >= deadline)
        assert call.sessions.empty()
        push(onset)
        second, _ = await call.sessions.get()
        push(continuation)
        call.resume_start.set()
        wire = bytearray()
        for _ in onset + continuation:
            ws, pcm = await call.mic.get()
            assert ws is second
            wire.extend(pcm)
        assert wire == azure_gpt_live.to_foundry(b''.join(onset + continuation))


@pytest.mark.asyncio
async def test_standby_waits_for_casual_playout_to_drain(capture, monkeypatch, tmp_path):
    async with standby_call(capture, monkeypatch, tmp_path) as call, asyncio.timeout(4):
        first, _ = await call.sessions.get()
        pcm = azure_gpt_live.to_foundry(b''.join(frames(5)))
        await first.send(json.dumps({'type': 'session.output_audio.delta',
                                    'delta': base64.b64encode(pcm).decode()}))
        await async_wait_until(lambda: call.bridge.received_audio == len(pcm))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + .45
        await async_wait_until(lambda: loop.time() >= deadline)
        assert call.closed.empty(), 'provider closed while its reply was still in Discord playout'
        for _ in range(5):
            assert call.mixer.read().strip(b'\0')
        assert await call.closed.get() is first


@pytest.mark.asyncio
async def test_standby_waits_for_delegated_work_to_finish(capture, monkeypatch, tmp_path):
    _, _, _, push, _, _ = capture
    async with standby_call(capture, monkeypatch, tmp_path, initially_muted=False) as call, asyncio.timeout(5):
        running, finish = asyncio.Event(), asyncio.Event()
        request = 'Ask Hermes for the exact disk space.'

        async def consult(guild, user, text, *, call_generation, **_):
            assert (guild, user, text) == (7, 42, request)
            running.set()
            await finish.wait()
            assert call.bridge.complete_turn(user, call_generation, text, 'Synthetic result.', interrupted=False)

        call.adapter._voice_input_callback = consult
        first, _ = await call.sessions.get()
        await call.initial_audio_started.wait()
        push(frames(5))
        await call.mic.get()
        await first.send(json.dumps({'type': 'session.input_transcript.delta', 'start_ms': 0, 'end_ms': 400,
                                     'delta': request}))
        await first.send(json.dumps({'type': 'session.delegation.created', 'offset_ms': 400,
                                     'delegation': {'id': 'work', 'target': 'client'}}))
        await running.wait()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + .80
        await async_wait_until(lambda: loop.time() >= deadline)
        assert call.closed.empty(), 'provider closed while its delegated result was pending'
        finish.set()
        result = await call.commentary.get()
        assert result['delegation_id'] == 'work' and result['content'] == 'Synthetic result.'
        assert await call.closed.get() is first


@pytest.mark.asyncio
async def test_standby_wake_keeps_long_speech_during_handshake(capture, monkeypatch, tmp_path):
    _, _, _, push, _, _ = capture
    async with standby_call(capture, monkeypatch, tmp_path, initially_muted=False) as call, asyncio.timeout(4):
        first, _ = await call.sessions.get()
        assert await call.closed.get() is first
        await first.wait_closed()
        speech = frames(46)  # Past the old 800 ms wake cap that discarded the request.
        push(speech[:5])
        second, _ = await call.sessions.get()
        push(speech[5:])
        call.resume_start.set()
        wire = bytearray()
        while len(wire) < len(azure_gpt_live.to_foundry(b''.join(speech))):
            ws, pcm = await call.mic.get()
            assert ws is second
            wire.extend(pcm)
        assert wire == azure_gpt_live.to_foundry(b''.join(speech))
        assert call.notices.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize('invalidate', ['thread', 'transport', 'receiver', 'policy', 'leave'])
async def test_standby_never_wakes_after_call_invalidation(capture, monkeypatch, tmp_path, invalidate):
    async with standby_call(capture, monkeypatch, tmp_path) as call, asyncio.timeout(4):
        first, _ = await call.sessions.get()
        assert await call.closed.get() is first
        await first.wait_closed()
        if invalidate == 'thread':
            call.adapter._voice_text_channels[7] = 9
        elif invalidate == 'transport':
            call.vc._connection.ws = object()
        elif invalidate == 'receiver':
            call.adapter._voice_receivers[7] = object()
        elif invalidate == 'policy':
            call.adapter._live_gate_version = object()
        else:
            call.adapter._voice_clients.pop(7)
        call.state.self_mute = False
        assert call.bridge.task is not None
        await call.bridge.task
        assert call.sessions.empty()


@pytest.mark.asyncio
async def test_standby_wake_discards_old_request_and_unsolicited_provider_output(capture, monkeypatch, tmp_path):
    async with standby_call(capture, monkeypatch, tmp_path) as call, asyncio.timeout(4):
        first, _ = await call.sessions.get()
        old_request = {'type': 'session.input_transcript.delta', 'start_ms': 0, 'end_ms': 400,
                       'delta': 'Ask Hermes for the exact disk space.'}
        await first.send(json.dumps(old_request))
        await async_wait_until(lambda: call.bridge.transcripts['input'])
        assert await call.closed.get() is first
        call.state.self_mute = False
        second, _ = await call.sessions.get()
        assert not call.bridge.transcripts['input']
        await second.send(json.dumps(old_request))
        await second.send(json.dumps({'type': 'session.delegation.created', 'offset_ms': 400,
                                      'delegation': {'id': 'old', 'target': 'client'}}))
        pcm = azure_gpt_live.to_foundry(frames(1)[0])
        await second.send(json.dumps({'type': 'session.output_audio.delta',
                                      'delta': base64.b64encode(pcm).decode()}))
        call.resume_start.set()
        await call.audio_started.wait()
        assert not call.bridge.transcripts['input']
        assert not call.bridge.received_audio
        assert call.bridge.pending_turn is None
        assert not capture[4]
