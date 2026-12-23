"""Replay authorized Discord RTP through Foundry and the real Discord packet writer."""
import asyncio
import base64
import json
import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import discord
import pytest
from dotenv import dotenv_values
from websockets.asyncio.server import serve

from plugins.platforms.discord.voice import azure_gpt_live
from plugins.platforms.discord.voice.fenced_playout import FencedPCM, FencedVoiceClient
from plugins.platforms.discord.voice.grok_audio import upsample_24k_mono_to_48k_stereo
from plugins.platforms.discord.voice_mixer import VoiceMixer
from tests.plugins.test_discord_nemotron_input import capture
from tests.waiting import async_wait_until


def test_azure_connection_uses_configured_resource_and_deployment():
    settings = {'endpoint': 'https://test-resource.openai.azure.com/', 'deployment': 'my-live-deployment'}
    assert azure_gpt_live.azure_connection(settings) == (
        'wss://test-resource.openai.azure.com/openai/v1/live/sessions', 'my-live-deployment')
    for endpoint in ('', 'http://test.openai.azure.com', 'https://test.openai.azure.com.example.net',
                     'https://test.openai.azure.com@elsewhere.net', 'https://test.openai.azure.com/path'):
        with pytest.raises(RuntimeError, match='discord.azure_gpt_live.endpoint'):
            azure_gpt_live.azure_connection({**settings, 'endpoint': endpoint})


@pytest.mark.asyncio
async def test_seed_visible_history_checks_access_and_bounds_text():
    perms = SimpleNamespace(view_channel=True, read_message_history=True, manage_threads=False)
    caller = SimpleNamespace(id=42)
    membership = None
    seen = []

    def message(text, *, author=42, bot=False, card=False, quiet=False):
        return SimpleNamespace(content=text, author=SimpleNamespace(id=author, bot=bot),
                               is_system=lambda: False, webhook_id=None, interaction_metadata=None,
                               flags=SimpleNamespace(suppress_notifications=quiet, suppress_embeds=quiet),
                               components=[object()] if card else [])

    async def history(*, limit):
        seen.append(limit)
        for msg in [message('ignore other bot', author=7, bot=True), message('ignore card', card=True),
                    message('[Voice] John: Do not misattribute me', author=11, bot=True),
                    message('🎙️ John: *Do not misattribute me*', author=11, bot=True, quiet=True),
                    message('<:caller:1584834031512453130> *Do not misattribute me*', author=11, bot=True, quiet=True),
                    message('*Do not seed this caption*', author=11, bot=True, quiet=True),
                    message('bot reply', author=11, bot=True), message('x' * 1500),
                    *(message(str(i)) for i in range(30))]:
            yield msg

    thread = SimpleNamespace(permissions_for=lambda _: perms, history=history, is_private=lambda: True,
                             get_member=lambda _: membership)
    assert await azure_gpt_live.seed_visible_history(thread, caller, 11) == []
    assert not seen
    membership = caller
    seed = await azure_gpt_live.seed_visible_history(thread, caller, 11)
    assert len(seed) == 24 and seen == [50]
    assert seed[0]['content'][0]['text'] == '21'
    assert seed[-2]['content'][0]['text'] == 'x' * 1200
    assert seed[-1]['role'] == 'assistant' and seed[-1]['content'][0]['text'] == 'bot reply'


@pytest.mark.asyncio
async def test_gpt_live_denied_caller_never_gets_capture(capture):
    adapter, receiver, _, _, _, _ = capture
    adapter._voice_reply_mutes = {}
    adapter._voice_clients[7].channel.members = [SimpleNamespace(id=42, bot=False)]
    adapter._voice_input_authorizer = lambda *_: False
    bridge = azure_gpt_live.FoundryInput(adapter, 7, receiver, 42, url='', deployment='test')
    bridge.enable_capture()
    with pytest.raises(PermissionError):
        await bridge.begin(VoiceMixer(), 'test-key')
    assert not bridge._capture_allowed(42)


@pytest.mark.asyncio
@pytest.mark.parametrize('close_codes', [(1011,), (1000,), (1011, 1011), (1008,)],
                         ids=['socket-drop', 'clean-socket-close', 'repeat-drop', 'policy-close'])
async def test_provider_recovery_keeps_discord_call(capture, monkeypatch, tmp_path, close_codes):
    adapter, receiver, _, push, _, _ = capture
    monkeypatch.setattr('hermes_constants.get_hermes_home', lambda: tmp_path)
    monkeypatch.setattr('speech.voice.live_policy.voice_section', dict)
    adapter._voice_reply_mutes = {}
    vc = adapter._voice_clients[7]
    caller = SimpleNamespace(id=42, bot=False)
    vc.channel.members = [caller]
    vc.channel.voice_states = {42: object()}
    adapter._is_allowed_user = lambda *a, **kw: True
    adapter._voice_input_authorizer = lambda *a: True
    damaged = asyncio.Event()
    reply = asyncio.Event()
    requests, sessions, starts, closed, notices, spoken = [], [], [], [], [], []
    mixer = VoiceMixer()
    bridge = azure_gpt_live.FoundryInput(adapter, 7, receiver, 42, url='', deployment='test')
    bridge.enable_capture()
    guild = SimpleNamespace(id=7, me=object(), get_member=lambda _: caller)

    async def notice(text, **kwargs):
        assert kwargs['silent']
        notices.append(text)
        return SimpleNamespace(id=1)

    channel = SimpleNamespace(id=8, guild=guild, send=notice, permissions_for=lambda _: SimpleNamespace(
        view_channel=True, read_message_history=True, send_messages=True))
    adapter._client = SimpleNamespace(get_channel=lambda _: channel, get_guild=lambda _: guild)

    async def consult(guild, user, text, *, call_generation, **kwargs):
        requests.append(text)
        bridge.complete_turn(user, call_generation, text, 'Fresh answer.', interrupted=False)

    async def peer(ws):
        start = json.loads(await ws.recv())
        assert start['type'] == 'session.start'
        assert len(sessions) < 2
        number = len(sessions)
        sessions.append(ws)
        starts.append(start['session'])
        await ws.send(json.dumps({'type': 'session.started'}))
        if number == 1 and len(close_codes) == 2:
            await ws.close(code=close_codes[1])
            return
        heard = False
        async for message in ws:
            event = json.loads(message)
            if event['type'] == 'session.input_audio.append' and not heard:
                if not base64.b64decode(event['audio']).strip(b'\x00'):
                    continue
                heard = True
                await ws.send(json.dumps({'type': 'session.input_transcript.delta', 'start_ms': 100,
                                          'end_ms': 250, 'delta': ['Clipped request', 'Fresh request'][number]}))
                await ws.send(json.dumps({'type': 'session.delegation.created', 'offset_ms': 300,
                                          'delegation': {'id': 'd-1', 'target': 'client'}}))
                if number == 0:
                    damaged.set()
                    await ws.close(code=close_codes[0])
                    return
            elif event['type'] == 'session.commentary.append':
                spoken.append(event['content'])
                if event['content'] == 'Fresh answer.':
                    reply.set()
            elif event['type'] == 'session.close':
                closed.append(number)
                await ws.send(json.dumps({'type': 'session.closed'}))
                return

    adapter._voice_input_callback = consult
    async with serve(peer, '127.0.0.1', 0) as server:
        bridge.url = f'ws://127.0.0.1:{next(iter(server.sockets)).getsockname()[1]}'
        try:
            await bridge.begin(mixer, 'test-key')
            for _ in range(10):
                push([b'\x00\x20' * 1920])
                await asyncio.sleep(.02)
                if damaged.is_set():
                    break
            await asyncio.wait_for(damaged.wait(), 2)
            if close_codes in ((1011, 1011), (1008,)):
                from unittest.mock import AsyncMock

                receiver._azure_gpt_live = True
                adapter._voice_live_calls = None
                adapter._on_voice_disconnect = None
                vc.disconnect = AsyncMock()
                listener = asyncio.create_task(adapter._voice_listen_loop(7, chained=bridge))
                adapter._voice_listen_tasks = {7: listener}
                adapter._voice_locks = {}
                adapter._voice_timeout_tasks = {}
                adapter._voice_mixers = {7: mixer}
                adapter._voice_sources = {}
                assert bridge.task is not None
                await asyncio.wait_for(asyncio.shield(bridge.task), 4)
                await asyncio.wait_for(listener, 2)
                vc.disconnect.assert_awaited_once_with(force=True)
                assert 7 not in adapter._voice_clients
                assert len(notices) == 1 and '/voice join' in notices[0]
                assert len(sessions) == len(close_codes) and not requests
                return
            await async_wait_until(lambda: len(sessions) == 2, timeout=4)
            assert not bridge.ended and adapter._voice_clients[7] is vc
            # The replacement session hears the caller as-is; GPT-Live decides what was missed.
            push([(b'\x00\x20' * 48 + b'\x00\xe0' * 48) * 20] * 2)
            await asyncio.wait_for(reply.wait(), 3)
            assert requests == ['Fresh request']
            assert 'reconnected' in starts[1]['instructions'] and 'reconnected' not in starts[0]['instructions']
            assert [m['role'] for m in starts[0]['input']] == ['developer'] and not starts[1]['input']
            assert not notices and not any('repeat' in text.casefold() for text in spoken)
        finally:
            await bridge.close()
    assert closed == [1]


@pytest.mark.asyncio
async def test_gpt_live_handoffs_reach_hermes_with_the_conversation_and_never_vanish():
    from collections import deque

    from plugins.platforms.discord.voice.azure_gpt_live.binding import TranscriptLedger
    from plugins.platforms.discord.voice.azure_gpt_live.bridge import FoundryInput
    from plugins.platforms.discord.voice.azure_gpt_live.handoff import FROM_CONVERSATION, Handoffs
    from plugins.platforms.discord.voice.azure_gpt_live.wire import DelegationCreated

    loop = asyncio.get_running_loop()
    ledger, sent, requests = TranscriptLedger(), [], []
    session = SimpleNamespace(loop=loop, ledger=ledger, running=lambda: True, closing=False, trace=lambda *a, **k: None,
                              mic=None, next_event_id=str, last_commentary=float('-inf'))

    async def send(kind, **fields):
        sent.append((kind, fields['delegation_id'], fields['content']))

    async def callback(_guild, user, text, *, call_generation, **_):
        requests.append((text, FoundryInput.recent_voice_context(bridge, user, call_generation, text)))

    session.send = send
    bridge = SimpleNamespace(owner=42, guild_id=7, pending_turn=None, pending_reply_frames=None,
                             approval_card=None, clarify_card=None,
                             context_before=None, session=session, _turn_updates=deque(),
                             _capture_generation=lambda: 1, _speaker_allowed=lambda _user: True, current=lambda *_: True,
                             adapter=SimpleNamespace(_voice_input_callback=callback))
    handoffs = Handoffs(bridge, session)
    earlier = loop.time() - 1

    async def hand_off(ident, offset, *, starts_turn=True):
        worker = asyncio.create_task(handoffs._handle(DelegationCreated(ident, 'client', offset)))
        if starts_turn:
            await async_wait_until(lambda: bridge.pending_turn is not None, timeout=3)
        else:
            await worker
        return worker

    # "Yes" to GPT-Live's own suggestion: Hermes gets the suggestion as context.
    ledger.add('output', (0, 900, 'Want me to check the disk too?'), now=earlier)
    ledger.add('input', (1000, 1200, 'Yes.'), now=earlier)
    first = await hand_off('d-1', 1300)
    assert requests[-1][0] == 'Yes.'
    assert 'Voice assistant: Want me to check the disk too?' in requests[-1][1]
    # A repeated handoff with no new words joins the running turn instead of being refused.
    await hand_off('d-2', 1400, starts_turn=False)
    assert sent[-1][:2] == ('session.thinking.append', 'd-2') and 'already working' in sent[-1][2]
    assert len(requests) == 1
    # Words spoken while that turn ran become the next turn once it finishes.
    ledger.add('input', (5000, 5400, 'Also check memory.'), now=earlier)
    bridge.pending_turn[2].set_result('Disk is fine.')
    await first
    assert ('session.commentary.append', 'd-1', 'Disk is fine.') in sent
    second = await hand_off('d-3', 5500)
    assert requests[-1][0] == 'Also check memory.'
    bridge.pending_turn[2].set_result('Memory is fine.')
    await second
    # A handoff with no new words and no running turn still reaches Hermes, with the conversation.
    third = await hand_off('d-4', 9000)
    assert requests[-1][0] == FROM_CONVERSATION and 'Caller: Yes. Also check memory.' in requests[-1][1]
    bridge.pending_turn[2].set_result('Done.')
    await third


@pytest.mark.asyncio
@pytest.mark.parametrize('during_final', [False, True], ids=['working', 'sending-final'])
async def test_running_hermes_turn_survives_provider_reset(capture, monkeypatch, tmp_path, during_final):
    from plugins.platforms.discord.voice.azure_gpt_live.session import ProviderSession

    adapter, receiver, _, push, _, _ = capture
    monkeypatch.setattr('hermes_constants.get_hermes_home', lambda: tmp_path)
    monkeypatch.setattr('speech.voice.live_policy.voice_section', dict)
    adapter._voice_reply_mutes = {}
    vc = adapter._voice_clients[7]
    caller = SimpleNamespace(id=42, bot=False)
    vc.channel.members = [caller]
    vc.channel.voice_states = {42: object()}
    adapter._is_allowed_user = lambda *a, **kw: True
    adapter._voice_input_authorizer = lambda *a: True
    guild = SimpleNamespace(id=7, me=object(), get_member=lambda _: caller)

    async def notice(text, **kwargs):
        return SimpleNamespace(id=1)

    channel = SimpleNamespace(id=8, guild=guild, send=notice, permissions_for=lambda _: SimpleNamespace(
        view_channel=True, read_message_history=True, send_messages=True))
    adapter._client = SimpleNamespace(get_channel=lambda _: channel, get_guild=lambda _: guild)
    bridge = azure_gpt_live.FoundryInput(adapter, 7, receiver, 42, url='', deployment='test')
    bridge.enable_capture()
    requests = []
    sessions = []
    resumed = []
    initial_chunks = []
    answer = 'Uptime is three days. ' * 35 if during_final else 'Up three days.'

    original_send = ProviderSession.send
    commentary_sends = 0

    async def send(self, kind, **fields):
        nonlocal commentary_sends
        if during_final and not self.recovering and kind == 'session.commentary.append':
            commentary_sends += 1
            if commentary_sends == 2:
                await self.ws.close(code=1011)
        await original_send(self, kind, **fields)

    monkeypatch.setattr(ProviderSession, 'send', send)

    async def consult(guild, user, text, *, call_generation, **kwargs):
        requests.append((user, call_generation, text))  # Hermes keeps working; no result yet.

    async def peer(ws):
        assert json.loads(await ws.recv())['type'] == 'session.start'
        number = len(sessions)
        sessions.append(ws)
        await ws.send(json.dumps({'type': 'session.started'}))
        async for message in ws:
            event = json.loads(message)
            if number == 0 and not requests and event['type'] == 'session.input_audio.append':
                if not base64.b64decode(event['audio']).strip(b'\x00') or len(sessions) > 1:
                    continue
                await ws.send(json.dumps({'type': 'session.input_transcript.delta', 'start_ms': 100,
                                          'end_ms': 250, 'delta': 'Check the uptime'}))
                await ws.send(json.dumps({'type': 'session.delegation.created', 'offset_ms': 300,
                                          'delegation': {'id': 'd-1', 'target': 'client'}}))
                await async_wait_until(lambda: requests, timeout=3)
                if not during_final:
                    await ws.close(code=1011)
                    return
            if event['type'] in {'session.thinking.append', 'session.commentary.append'}:
                if number == 0:
                    initial_chunks.append(event['content'])
                else:
                    resumed.append((event['type'], event['delegation_id'], event['content']))
            elif event['type'] == 'session.close':
                await ws.send(json.dumps({'type': 'session.closed'}))
                return

    adapter._voice_input_callback = consult
    async with serve(peer, '127.0.0.1', 0) as server:
        bridge.url = f'ws://127.0.0.1:{next(iter(server.sockets)).getsockname()[1]}'
        try:
            await bridge.begin(VoiceMixer(), 'test-key')
            for _ in range(20):
                push([b'\x00\x20' * 1920])
                await asyncio.sleep(.02)
                if requests:
                    break
            if not during_final:
                await async_wait_until(lambda: any('earlier request' in c for _, _, c in resumed), timeout=4)
            else:
                await async_wait_until(lambda: requests, timeout=3)
            (user, generation, text), = requests
            assert bridge.complete_turn(user, generation, text, answer, interrupted=False)
            await async_wait_until(lambda: any(kind == 'session.commentary.append' for kind, _, _ in resumed),
                                   timeout=4)
            assert during_final == bool(initial_chunks)
            final_chunks = [(delegation, content) for kind, delegation, content in resumed
                            if kind == 'session.commentary.append']
            assert all(delegation is None for delegation, _ in final_chunks)
            assert ''.join(initial_chunks + [content for _, content in final_chunks]) == answer
            assert len(sessions) == 2 and len(requests) == 1 and bridge.pending_turn is None
        finally:
            await bridge.close()


@pytest.mark.asyncio
async def test_tool_start_is_spoken_only_after_a_quiet_stretch():
    from collections import deque
    from plugins.platforms.discord.voice.azure_gpt_live.handoff import Handoffs

    loop = asyncio.get_running_loop()
    sent = []

    async def send(kind, **fields):
        sent.append((kind, fields['content']))

    session = SimpleNamespace(loop=loop, running=lambda: True, send=send, trace=lambda *a, **k: None,
                              next_event_id=lambda prefix: prefix, mic=None,
                              last_mouth=loop.time() - 30, last_commentary=loop.time() - 30)
    turn = ('g', 'Check the Pi', loop.create_future())
    bridge = SimpleNamespace(owner=42, pending_turn=turn, _turn_updates=deque(), approval_card=None,
                             clarify_card=None, _capture_generation=lambda: 'g', _speaker_allowed=lambda _: True)
    handoffs = Handoffs(bridge, session)
    handoffs.active_turn, handoffs.active_delegation = turn, 'd-1'
    bridge._turn_updates.extend([(turn, 'thinking', 'Hermes is now running uptime.'),
                                 (turn, 'thinking', 'Hermes is now reading x.md.')])
    await handoffs.flush_updates()
    assert sent == [('session.commentary.append', 'Hermes is now running uptime.'),
                    ('session.thinking.append', 'Hermes is now reading x.md.')]


@pytest.mark.asyncio
async def test_dead_foundry_listener_disconnects_its_call(capture):
    from unittest.mock import AsyncMock

    adapter, receiver, _, _, _, _ = capture
    receiver._azure_gpt_live = True
    adapter._voice_live_calls = None
    adapter._on_voice_disconnect = None
    caller = SimpleNamespace(id=42)
    guild = SimpleNamespace(id=7, me=object(), get_member=lambda _: caller)
    perms = SimpleNamespace(view_channel=True, read_message_history=True, send_messages=True)
    channel = SimpleNamespace(id=8, guild=guild, permissions_for=lambda _: perms, send=AsyncMock())
    adapter._client = SimpleNamespace(get_channel=lambda _: channel)
    adapter.leave_voice_channel = AsyncMock(side_effect=lambda guild_id: adapter._voice_receivers.pop(guild_id))
    bridge = azure_gpt_live.FoundryInput(adapter, 7, receiver, 42, url='', deployment='test')
    bridge.task = asyncio.get_running_loop().create_future()
    bridge.task.set_result(None)
    task = asyncio.create_task(adapter._voice_listen_loop(7, chained=bridge))
    adapter._voice_listen_tasks = {7: task}
    await asyncio.wait_for(task, 2)
    adapter.leave_voice_channel.assert_awaited_once_with(7)
    assert channel.send.await_args.args == ('Left voice channel.',)
    assert 7 not in adapter._voice_listen_tasks


@pytest.mark.asyncio
async def test_discord_speaking_indicator_tracks_sent_audio(monkeypatch):
    from unittest.mock import AsyncMock

    from plugins.platforms.discord.voice import fenced_playout

    ws = SimpleNamespace(speak=AsyncMock())
    vc = object.__new__(fenced_playout.FencedVoiceClient)
    vc._connection = SimpleNamespace(ws=ws)
    vc.is_connected = lambda: True
    vc.track_speech_activity = True
    clock = [10.0]
    monkeypatch.setattr(fenced_playout, 'time', SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(discord.VoiceClient, 'send_audio_packet', lambda *args, **kwargs: None)
    await vc.sync_speaking_indicator()
    vc.send_audio_packet(b'\0\x20' * 1920)
    await vc.sync_speaking_indicator()
    vc.send_audio_packet(bytes(3840))
    clock[0] += .05
    await vc.sync_speaking_indicator()
    clock[0] += .10
    await vc.sync_speaking_indicator()
    assert [call.args[0] for call in ws.speak.await_args_list] == [
        discord.SpeakingState.none, discord.SpeakingState.voice, discord.SpeakingState.none,
    ]


def test_foundry_mic_pacer_recovers_from_small_delays_without_unbounded_catchup():
    start = 10.0
    assert azure_gpt_live.next_mic_tick(start, 10.006) == pytest.approx(10.02)
    assert azure_gpt_live.next_mic_tick(start, 10.05) == pytest.approx(10.02)
    assert azure_gpt_live.next_mic_tick(start, 11) == pytest.approx(10.94)


def _tone(level: int, ms: int) -> bytes:
    """24 kHz mono PCM: a square wave whose amplitude labels the chunk."""
    return (level.to_bytes(2, 'little', signed=True) * 12 + (-level).to_bytes(2, 'little', signed=True) * 12) * ms


def _played_levels(mixer, frames, labels):
    """The labelled chunks Discord would send, in order; fade-in frames are unlabelled."""
    import numpy as np

    levels = []
    for _ in range(frames):
        peak = int(np.abs(np.frombuffer(bytes(mixer.read()), dtype='<i2')).max())
        if peak in labels and (not levels or levels[-1] != peak):
            levels.append(peak)
    return levels


def test_playout_keeps_a_normal_burst_whole_and_in_order():
    from plugins.platforms.discord.voice.azure_gpt_live.playout import Playout

    mixer = VoiceMixer()
    playout = Playout(mixer)
    assert playout.reserve(lambda: True)
    # A provider burst well past real time while Discord reads nothing.
    levels = [1000 + 100 * index for index in range(30)]
    for level in levels:
        assert playout.accept(_tone(level, 100))
    assert playout.queued_ms == 3000 and playout.draining
    assert _played_levels(mixer, 150, levels) == levels


def test_playout_stalled_past_the_bound_fails_without_dropping_speech():
    from plugins.platforms.discord.voice.azure_gpt_live import playout as module

    mixer = VoiceMixer()
    playout = module.Playout(mixer)
    assert playout.reserve(lambda: True)
    for _ in range(int(module.MAX_QUEUED_SECONDS * 10)):
        playout.accept(_tone(2000, 100))
    with pytest.raises(module.PlayoutStalled):
        playout.accept(_tone(3000, 100))
    assert playout.queued_ms == module.MAX_QUEUED_SECONDS * 1000


def test_playout_drops_provider_silence_behind_a_backlog_but_never_speech():
    from plugins.platforms.discord.voice.azure_gpt_live.playout import Playout

    mixer = VoiceMixer()
    playout = Playout(mixer)
    assert playout.reserve(lambda: True)
    assert not playout.accept(bytes(4800))  # Silence on an empty queue still plays.
    assert playout.accept(_tone(2000, 600))
    for _ in range(50):  # GPT-Live streams silence between turns, ahead of the wall clock.
        assert not playout.accept(bytes(4800))
    assert playout.accept(_tone(2500, 100))
    assert playout.queued_ms == 800
    assert _played_levels(mixer, 45, {2000, 2500}) == [2000, 2500]


@pytest.mark.asyncio
@pytest.mark.parametrize('stall', [.3, 1.5], ids=['repeated', 'reply-handoff'])
async def test_mic_pump_sends_caller_speech_through_event_loop_stalls(stall):
    # 1.5 s matches a live stall as a Hermes result landed; it used to end the provider session.
    from plugins.platforms.discord.voice.azure_gpt_live.mic import MicPump
    from plugins.platforms.discord.voice.receiver import ChainedPCM

    loop = asyncio.get_running_loop()
    started = loop.time()
    delivered = 0
    voiced = _tone(2000, 20) * 4  # 20 ms of Discord 48 kHz stereo PCM.

    def poll():
        nonlocal delivered
        due = int((loop.time() - started) / .02)
        frames = [ChainedPCM(1, 7, 0, voiced, None) for _ in range(due - delivered)]
        delivered = due
        return 1, 1, frames

    receiver = SimpleNamespace(poll_chained_pcm=poll, chained_backlog_bytes=lambda _owner: 0,
                               stream_is_current=lambda *_: True)
    bridge = SimpleNamespace(receiver=receiver, owner=7, capture_generation=1, _refresh_grants=lambda: None,
                             _current=lambda *_: True, _speaker_allowed=lambda _owner: True)
    sent = 0
    next_stall = started + .3

    async def send(_message):
        nonlocal sent, next_stall
        sent += 1
        if loop.time() >= next_stall:
            time.sleep(stall)  # noqa: ASYNC251 -- deliberately block the loop while the caller keeps talking.
            next_stall = loop.time() + (.3 if stall < 1 else float('inf'))

    pump = MicPump(bridge, send, on_activity=lambda _now: None,
                   on_fresh_input=lambda: None, running=lambda: loop.time() - started < 3.0)
    await pump.run()
    assert pump.backlog_bytes() < 48_000 // 2


@pytest.mark.asyncio
async def test_mic_backlog_past_the_bound_drops_oldest_audio_not_the_session():
    import numpy as np

    from plugins.platforms.discord.voice.azure_gpt_live.mic import MAX_PENDING_BYTES, MicPump
    from plugins.platforms.discord.voice.receiver import ChainedPCM

    frame = 960  # 20 ms of 24 kHz mono PCM16.
    stereo = lambda level: np.repeat(np.frombuffer(_tone(level, 20), dtype='<i2'), 4).tobytes()
    backlog = [stereo(1000)] * 20 + [stereo(3000)] * (MAX_PENDING_BYTES // frame)
    polled = False

    def poll():
        nonlocal polled
        frames, polled = ([] if polled else [ChainedPCM(1, 7, 0, b''.join(backlog), None)]), True
        return 1, 1, frames

    receiver = SimpleNamespace(poll_chained_pcm=poll, chained_backlog_bytes=lambda _owner: 0,
                               stream_is_current=lambda *_: True)
    bridge = SimpleNamespace(receiver=receiver, owner=7, capture_generation=1, _refresh_grants=lambda: None,
                             _current=lambda *_: True, _speaker_allowed=lambda _owner: True)
    sent = []

    async def send(message):
        sent.append(np.frombuffer(base64.b64decode(json.loads(message)['audio']), dtype='<i2'))

    pump = MicPump(bridge, send, on_activity=lambda _now: None,
                   on_fresh_input=lambda: None, running=lambda: len(sent) < 5)
    await pump.run()
    assert pump.dropped_bytes == 20 * frame
    assert [int(abs(chunk).max()) for chunk in sent] == [3000] * 5


@pytest.mark.asyncio
async def test_stall_watch_names_the_code_holding_the_call_loop():
    from plugins.platforms.discord.voice.azure_gpt_live.stall import StallWatch

    events = []
    watch = StallWatch(asyncio.get_running_loop(), lambda kind, **fields: events.append((kind, fields)))
    watch.start()

    def hold_the_loop():
        time.sleep(.4)

    try:
        await asyncio.sleep(.1)
        hold_the_loop()
        await asyncio.sleep(.2)
    finally:
        watch.stop()
    stacks = [fields['stack'] for kind, fields in events if kind == 'loop_stall_stack']
    assert stacks and any('hold_the_loop' in line for line in stacks[0])
    assert any(kind == 'loop_stall' and fields['ms'] >= 300 for kind, fields in events)


@pytest.mark.asyncio
async def test_stall_watch_names_the_thread_holding_the_interpreter(monkeypatch):
    import gc
    import threading
    from plugins.platforms.discord.voice.azure_gpt_live import stall

    monkeypatch.setattr(stall, 'GC_PAUSE_SECONDS', 0)
    events = []
    watch = stall.StallWatch(asyncio.get_running_loop(), lambda kind, **fields: events.append((kind, fields)))
    started = time.perf_counter()
    sum(range(2_000_000))
    n = int(2_000_000 * .3 / (time.perf_counter() - started))

    def hog_the_gil():
        for _ in range(4):
            sum(range(n))  # One C call: no other Python thread runs until it returns.

    watch.start()
    try:
        await asyncio.sleep(.1)
        hog = threading.Thread(target=hog_the_gil, name='turn-worker')
        hog.start()
        await asyncio.to_thread(hog.join)
        gc.collect()
        await asyncio.sleep(.2)
    finally:
        watch.stop()
    stalls = [fields['threads'] for kind, fields in events if kind == 'process_stall']
    assert any('hog_the_gil' in ' '.join(stack) for threads in stalls for stack in threads.values()), stalls
    assert any(kind == 'gc_pause' for kind, _ in events), events


def test_playout_from_a_closed_session_never_reaches_the_next_one():
    from plugins.platforms.discord.voice.azure_gpt_live.playout import Playout

    mixer = VoiceMixer()
    old = Playout(mixer)
    assert old.reserve(lambda: True)
    old.accept(_tone(2000, 500))
    old.stop()
    old.accept(_tone(2100, 100))  # A late provider delta after close.
    new = Playout(mixer)
    assert new.reserve(lambda: True)
    new.accept(_tone(3000, 100))
    assert _played_levels(mixer, 20, {2000, 2100, 3000}) == [3000]


@pytest.mark.asyncio
async def test_transcript_post_uses_exact_channel_and_suppresses_notifications():
    from unittest.mock import AsyncMock
    from plugins.platforms.discord.voice import foundry_captions

    owner = SimpleNamespace(id=42, display_name='John')
    bot = SimpleNamespace(id=41)
    guild = SimpleNamespace(id=7, me=bot, get_member=lambda uid: owner if uid == 42 else None)
    perms = SimpleNamespace(view_channel=True, read_message_history=True, send_messages=True)
    channel = SimpleNamespace(id=555, guild=guild, permissions_for=lambda _: perms, send=AsyncMock())
    client = SimpleNamespace(get_channel=lambda _: channel)
    settings = SimpleNamespace(enabled=False, edit_interval=.8, buffer_threshold=24)

    async def publish(guild_id, text_id, owner_id):
        captions = foundry_captions.LiveCaptions(client, guild_id, text_id, owner_id, config=settings,
                                                is_current=lambda: True, on_post=lambda _: None)
        captions.append('input', 0, 400, 'Hello @everyone.')
        captions.append('output', 100, 500, 'Unplayed words.')
        await captions.flush(0)
        await captions.flush(1)

    await publish(7, 555, 42)
    assert [call.args[0] for call in channel.send.await_args_list] == [
        '🎙️ John: *Hello @everyone.*', '🤖 *Unplayed words.*',
    ]
    for call in channel.send.await_args_list:
        assert call.kwargs['silent'] and call.kwargs['suppress_embeds']
        assert call.kwargs['allowed_mentions'].to_dict()['parse'] == []
    await publish(7, 556, 42)
    await publish(8, 555, 42)
    await publish(7, 555, 43)
    perms.view_channel = False
    await publish(7, 555, 42)
    assert channel.send.await_count == 2
    perms.view_channel = True

    async def lose_read_access_after_first_caption(*args, **kwargs):
        perms.read_message_history = False
        return SimpleNamespace(id=1)

    channel.send.reset_mock(side_effect=True)
    channel.send.side_effect = lose_read_access_after_first_caption
    await publish(7, 555, 42)
    channel.send.assert_awaited_once()


@pytest.mark.asyncio
async def test_live_caption_edit_backoff_and_current_check():
    from unittest.mock import AsyncMock
    from plugins.platforms.discord.voice.foundry_captions import LiveCaptions

    owner = SimpleNamespace(id=42, display_name='John')
    guild = SimpleNamespace(id=7, me=object(), get_member=lambda _: owner)
    perms = SimpleNamespace(view_channel=True, read_message_history=True, send_messages=True)
    edit = AsyncMock(side_effect=[discord.RateLimited(2), None])
    message = SimpleNamespace(id=1, edit=edit)
    channel = SimpleNamespace(id=555, guild=guild, permissions_for=lambda _: perms,
                              send=AsyncMock(return_value=message))
    client = SimpleNamespace(get_channel=lambda _: channel)
    current = True
    writer = LiveCaptions(client, 7, 555, 42, config=SimpleNamespace(edit_interval=.8, buffer_threshold=24),
                          is_current=lambda: current, on_post=lambda _: None)
    writer.append('output', 0, 400, 'Hello')
    assert writer.ready(0)
    await writer.flush(0)
    writer.append('output', 400, 800, ' world.')
    assert not writer.ready(.79) and writer.ready(.8)
    await writer.flush(.8)
    writer.append('input', 750, 1100, 'Another speaker.')
    writer.append('output', 800, 1200, ' Here are more words than the threshold.')
    assert not writer.ready(2.79) and writer.ready(2.81)
    await writer.flush(2.81)
    assert edit.await_args_list[-1].kwargs['content'] == '🤖 *Hello world. Here are more words than the threshold.*'
    assert channel.send.await_count == 1
    writer.append('output', 1200, 1500, ' Must not land.')
    current = False
    await writer.flush(5)
    assert edit.await_count == 2 and channel.send.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize('recover', [True, False])
async def test_live_captions_recover_after_ambiguous_post(recover):
    from unittest.mock import AsyncMock
    from plugins.platforms.discord.voice.foundry_captions import LiveCaptions

    owner = SimpleNamespace(id=42, display_name='John')
    guild = SimpleNamespace(id=7, me=object(), get_member=lambda _: owner)
    perms = SimpleNamespace(view_channel=True, read_message_history=True, send_messages=True)
    stored = {}
    nonces = []
    posted = []

    async def send(content, **kwargs):
        nonce = kwargs.get('nonce')
        nonces.append(nonce)
        fresh = nonce not in stored
        message = stored.setdefault(nonce, SimpleNamespace(id=len(stored) + 1, content=content, edit=AsyncMock()))
        if len(stored) == 1 and (fresh or not recover):
            raise discord.DiscordServerError(SimpleNamespace(status=503, reason='Unavailable'), 'synthetic')
        return message

    channel = SimpleNamespace(id=555, guild=guild, permissions_for=lambda _: perms, send=send)
    writer = LiveCaptions(SimpleNamespace(get_channel=lambda _: channel), 7, 555, 42,
                          config=SimpleNamespace(edit_interval=.8, buffer_threshold=24),
                          is_current=lambda: True, on_post=lambda message: posted.append(message.id))
    writer.append('output', 0, 300, 'First caption')
    await writer.flush(0)
    assert not writer.ready(.1)
    writer.append('output', 300, 500, ' continues.')
    await writer.flush(5)
    if recover:
        stored[nonces[0]].edit.assert_awaited_once()
        assert stored[nonces[0]].edit.call_args.kwargs['content'] == '🤖 *First caption continues.*'
    else:
        await writer.flush(10)
        writer.append('output', 500, 600, ' More of the lost phrase.')
    writer.append('output', 3000, 3300, 'Next phrase.')
    for now in (20, 21):
        await writer.flush(now)
    assert all(nonces) and len(set(nonces)) == 2
    assert nonces[:-1] == [nonces[0]] * (2 if recover else 3)
    assert posted == ([1, 2] if recover else [2])


@pytest.mark.asyncio
async def test_caption_avatars_follow_speaker_groups():
    from unittest.mock import AsyncMock

    from plugins.platforms.discord.voice.foundry_captions import LiveCaptions

    caller_icon, bot_icon = '<:caller:123456789012345678>', '<:bot:123456789012345679>'
    owner = SimpleNamespace(id=42, display_name='John')
    guild = SimpleNamespace(id=7, me=object(), get_member=lambda _: owner)
    perms = SimpleNamespace(view_channel=True, read_message_history=True, send_messages=True)
    sent = []

    async def send(content, **kwargs):
        message = SimpleNamespace(id=len(sent), content=content, edit=AsyncMock())
        sent.append(message)
        return message

    channel = SimpleNamespace(id=555, guild=guild, permissions_for=lambda _: perms, send=send)
    writer = LiveCaptions(SimpleNamespace(get_channel=lambda _: channel), 7, 555, 42,
                          config=SimpleNamespace(edit_interval=.8, buffer_threshold=24),
                          is_current=lambda: True, on_post=lambda _: None,
                          caller_emoji=caller_icon, assistant_emoji=bot_icon)
    events = [('input', 0, 400, 'First'), ('input', 1600, 2000, ' phrase.'),
              ('input', 4000, 4400, 'Still me.'), ('input', 11400, 11800, 'Me again.'),
              ('output', 12200, 12600, 'Your turn is over.')]
    for now, event in enumerate(events):
        writer.append(*event)
        while writer.ready(float(now)):
            await writer.flush(float(now))
    sent[0].edit.assert_awaited_once()
    assert sent[0].edit.call_args.kwargs['content'] == f'{caller_icon} *First phrase.*'
    assert [message.content for message in sent] == [
        f'{caller_icon} *First*', '*Still me.*', f'{caller_icon} *Me again.*', f'{bot_icon} *Your turn is over.*',
    ]


def test_voice_idle_pauses_for_work_and_reply_then_restarts():
    from plugins.platforms.discord.voice.azure_gpt_live import VoiceIdleTimer

    timer = VoiceIdleTimer(0, idle_seconds=120, warning_seconds=15, work_seconds=600)
    assert timer.check(105) == 'warn'
    assert timer.check(110, busy=True) is None
    assert not timer.warning_current
    assert timer.check(250, busy=True) is None
    assert timer.check(270) is None
    assert timer.check(374) is None
    assert timer.check(375) == 'warn'
    assert timer.check(390) == 'idle_timeout'


def test_voice_idle_caps_stuck_work_even_with_caller_activity():
    from plugins.platforms.discord.voice.azure_gpt_live import VoiceIdleTimer

    timer = VoiceIdleTimer(0, idle_seconds=120, warning_seconds=15, work_seconds=600)
    assert timer.check(10, busy=True) is None
    timer.caller_activity(590)
    assert timer.check(609, busy=True) is None
    assert timer.check(610, busy=True) == 'work_timeout'


def test_spoken_card_requires_its_own_code_and_explicit_prefix():
    from plugins.platforms.discord.voice.foundry_cards import SpokenClarify

    answers = []
    card = SpokenClarify('seven four', lambda text: answers.append(text) is None)
    assert not card.answer('yes')
    assert not card.answer('Answer five six blue.')
    assert card.answer('Answer seven four: Blue bicycle.')
    assert not card.answer('Answer seven four: Green turtle.')
    assert answers == ['Blue bicycle.']


def test_streamed_reply_speaks_new_complete_sentences_before_final():
    from plugins.platforms.discord.voice.foundry_reply import ReplySpeechStream

    stream = ReplySpeechStream()
    assert stream.snapshot('The first result is red apple. The next') == 'The first result is red apple.'
    assert not stream.snapshot('The first result is red apple. The next')
    assert stream.snapshot('The first result is red apple. The next result is green turtle. And') == ' The next result is green turtle.'
    assert stream.remaining('The first result is red apple. The next result is green turtle. And we are done.') == ' And we are done.'
    assert stream.remaining('A corrected result.') == 'A corrected result.'
    stream.reset()
    assert stream.remaining('The first result is red apple.') == 'The first result is red apple.'


def test_spoken_approval_only_resolves_the_card_named_by_its_code(monkeypatch):
    import threading
    from approval import gate
    from plugins.platforms.discord.voice.foundry_cards import SpokenApproval

    other = SimpleNamespace(data={'request_id': 'other'}, event=threading.Event())
    target = SimpleNamespace(data={'request_id': 'target'}, event=threading.Event(),
                             card_deny_only=True, authority={'requester': '42', 'approvers': ['42']})
    monkeypatch.setitem(gate._gateway_queues, 'voice-test', [other, target])
    card = SpokenApproval('maple paper river', lambda choice: bool(gate.resolve_gateway_approval_card(
        'voice-test', choice, 'target', actor_id='42')))
    assert not card.answer('yes')
    assert not card.answer('approve once maple paper river')  # Card was not allowed to approve.
    target.card_deny_only = False
    assert not card.answer('approve always maple paper river')
    assert not card.answer('approve once maple paper ocean')
    assert card.answer('Approve once, maple paper river.')
    assert target.result == 'once' and target.event.is_set() and not other.event.is_set()
    assert not card.answer('deny maple paper river')


@pytest.mark.asyncio
@pytest.mark.parametrize('live', [pytest.param(False, id='loopback'),
    pytest.param('late-delegation', id='loopback-late-delegation'),
    pytest.param('progress', id='loopback-progress'),
    pytest.param('steer', id='loopback-steer'),
    pytest.param('replace', id='loopback-replace'),
    pytest.param('slash-followup', id='loopback-slash-followup'),
    pytest.param('barge', id='loopback-barge'),
    pytest.param('barge-flat', id='loopback-barge-plugin-import'),
    pytest.param('aside', id='loopback-aside'),
    pytest.param('side-question', id='loopback-side-question'),
    pytest.param('voice-style', id='loopback-voice-style'),
    pytest.param('voice-card', id='loopback-voice-card'),
    pytest.param('stream', id='loopback-stream-reply'),
    pytest.param('normal-text', id='loopback-normal-text'),
    pytest.param('limit', id='loopback-idle'),
    pytest.param(True, marks=pytest.mark.live, id='azure'),
    pytest.param('uptime', marks=pytest.mark.live, id='azure-uptime')])
async def test_foundry_discord_audio(capture, monkeypatch, live, tmp_path):
    from unittest.mock import AsyncMock, Mock

    monkeypatch.setattr('hermes_constants.get_hermes_home', lambda: tmp_path)
    late_delegation = live == 'late-delegation'
    progress = live == 'progress'
    steering = live == 'steer'
    side_question = live == 'side-question'
    replacing = live == 'replace'
    slash_followup = live == 'slash-followup'
    flat_mixer = live == 'barge-flat'
    barge = live in ('barge', 'barge-flat')
    aside = live == 'aside'
    style = live == 'voice-style'
    card = live == 'voice-card'
    streaming = live == 'stream'
    normal_text = live == 'normal-text'
    secret = 'sk-livetest-abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ'
    normal_reply = ('## Full result\n\n- **Details:** `check --verbose`\n\n' +
                    'Here is another detail. 🧪\n' * 40 + '\n' + 'é' * 275 +
                    f'\nAuthorization: Bearer {secret}\n\nFinal line.')
    normal_frames = []
    limited = live == 'limit'
    if progress:
        live = False
        # A real delegation must survive past the ordinary idle deadline.
        monkeypatch.setattr(azure_gpt_live.idle, 'IDLE_SECONDS', 2.0)
        monkeypatch.setattr(azure_gpt_live.idle, 'IDLE_WARNING_SECONDS', 0.5)
    if limited:
        monkeypatch.setattr(azure_gpt_live.idle, 'IDLE_SECONDS', 3.5)
        monkeypatch.setattr(azure_gpt_live.idle, 'IDLE_WARNING_SECONDS', 1.0)
    if steering or side_question or replacing or slash_followup or limited or barge or aside or style or card or streaming or normal_text or late_delegation:
        live = False
    path = os.environ.get('FOUNDRY_LIVE_SMOKE_ENV')
    if live and not path:
        pytest.skip('set FOUNDRY_LIVE_SMOKE_ENV explicitly for the bounded Azure test')
    key = dotenv_values(Path(path), interpolate=False).get(azure_gpt_live.KEY) if live and path else 'test-key'
    assert key, 'Foundry API key not configured'
    monkeypatch.setattr('speech.voice.live_policy.voice_section', lambda: {'gpt_live': {'voice': 'ripple'}})
    adapter, receiver, _, push, sink, _ = capture
    adapter._voice_reply_mutes = {}
    notices = []
    limit_warning = asyncio.Event()
    if limited:
        async def send_notice(text, **kwargs):
            assert kwargs['silent'] and not kwargs['allowed_mentions'].everyone
            notices.append(text)
            if text.startswith('Voice will disconnect'):
                limit_warning.set()
            return SimpleNamespace(id=len(notices))

        member = SimpleNamespace(id=42, display_name='John', bot=False)
        guild = SimpleNamespace(id=7, me=object(), get_member=lambda uid: member if uid == 42 else None)
        target = SimpleNamespace(id=123, guild=guild, send=send_notice, permissions_for=lambda _: SimpleNamespace(
            view_channel=True, read_message_history=True, send_messages=True))
        adapter._voice_text_channels = {7: 123}
        adapter._client = SimpleNamespace(get_channel=lambda channel_id: target if channel_id == 123 else None,
                                          get_guild=lambda guild_id: guild if guild_id == 7 else None)
        adapter._voice_clients[7].channel.voice_states = {42: object()}
    adapter._foundry_seed_history = AsyncMock(return_value=[
        {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'The test marker is blue bicycle.'}]},
        {'type': 'message', 'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'Noted.'}]},
    ])
    adapter._committed_reply_playout_enabled = lambda: False
    channel = adapter._voice_clients[7].channel
    owner = SimpleNamespace(id=42, bot=False)
    other = SimpleNamespace(id=43, bot=False)
    channel.members = [owner]
    assert azure_gpt_live.private_owner(channel, {'user_id': '42'}) == 42
    channel.members.append(other)
    assert azure_gpt_live.private_owner(channel, {'user_id': '42'}) is None
    channel.members.pop()
    if live and path:
        import yaml
        config = yaml.safe_load(Path(path).with_name('config.yaml').read_text())
        url, deployment = azure_gpt_live.azure_connection(config['discord']['azure_gpt_live'])
    else:
        url, deployment = '', 'synthetic-live-deployment'
    bridge = azure_gpt_live.FoundryInput(adapter, 7, receiver, 42, url=url, deployment=deployment)
    if flat_mixer:
        # The gateway loads the adapter as a plugin; it prefers flat sibling
        # imports, while the Azure bridge is imported from the bundled package.
        monkeypatch.syspath_prepend(str(Path(azure_gpt_live.__file__).resolve().parents[2]))
        import voice_mixer as plugin_mixer

        mixer = plugin_mixer.VoiceMixer()
        frame_type = plugin_mixer.FencedPCM
        writer_type = plugin_mixer.fenced_playout.FencedVoiceClient
    else:
        mixer = VoiceMixer()
        frame_type = FencedPCM
        writer_type = FencedVoiceClient
    adapter._voice_mixers = {7: mixer}
    adapter._is_allowed_user = lambda *a, **kw: True
    adapter._voice_input_authorizer = Mock(return_value=True)
    bridge.enable_capture()
    denied_pcm = b'\x00\x40' * 1920
    push([denied_pcm], uid=42)  # Before the call has a grant.
    assert not receiver._decoders
    wire = bytearray()
    sent = []
    delegation_reply = asyncio.Event()
    handoff_started = asyncio.Event()
    tool_update_seen = asyncio.Event()
    periodic_reminder_seen = asyncio.Event()
    correction_seen = asyncio.Event()
    stop_seen = asyncio.Event()
    aside_seen = asyncio.Event()
    style_seen = asyncio.Event()
    first_sentence = asyncio.Event()
    second_sentence = asyncio.Event()
    finish_barged_turn = asyncio.Event()
    requests = []
    corrections = []

    async def route_followup(guild, user, generation, original, utterance, *, is_current):
        assert (guild, user, original) == (7, 42, 'What did we decide earlier?')
        assert generation == bridge.capture_generation
        assert is_current()
        corrections.append(utterance)
        if side_question:
            return 'RTP means Real-time Transport Protocol.'
        if replacing:
            return 'Should I change the current task?'
        assert steering
        return 'I’ve passed the correction.'

    adapter._foundry_followup_callback = route_followup

    async def voice_input(guild, user, text, *, consult, call_generation, capture_is_current):
        requests.append((guild, user, text))
        assert consult and capture_is_current()
        handoff_started.set()
        if progress or live == 'uptime':
            assert bridge.queue_turn_update(user, call_generation, text, 'commentary', 'Checking the test now.')
            assert bridge.queue_turn_update(user, call_generation, text, 'thinking', 'Hermes started a tool.')
            assert not bridge.queue_turn_update(user, 'old-call', text, 'commentary', 'Stale update.')
        if progress:
            await asyncio.wait_for(tool_update_seen.wait(), 2)
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(periodic_reminder_seen.wait(), 4)
        if steering or side_question or replacing or slash_followup:
            await asyncio.wait_for(correction_seen.wait(), 2)
        if barge:
            await asyncio.wait_for(finish_barged_turn.wait(), 5)
        if aside:
            assert bridge.queue_turn_update(user, call_generation, text, 'thinking', 'Hermes started a tool.')
            await asyncio.wait_for(aside_seen.wait(), 4)
        if style:
            await asyncio.wait_for(style_seen.wait(), 4)
        if card:
            from approval.clarify_gateway import register, wait_for_response
            entry = register('lab-card', 'lab-voice-card', 'Which marker?', ['Blue bicycle', 'Green turtle'])
            assert not bridge.queue_clarify('old-call', text, entry, 'Which marker?')
            assert bridge.queue_clarify(call_generation, text, entry, 'Which marker?')
            assert await asyncio.to_thread(wait_for_response, entry.clarify_id, 4) == 'Blue bicycle'
        if streaming:
            from gateway.platforms.base import SendResult
            from gateway.stream_consumer import GatewayStreamConsumer, StreamConsumerConfig

            async def accepted(**kwargs):
                return SendResult(success=True, message_id='12345')

            def relay(value, boundary):
                assert bridge.queue_turn_update(user, call_generation, text,
                                                'reply_boundary' if boundary else 'reply_snapshot', value)

            consumer = GatewayStreamConsumer(
                adapter=SimpleNamespace(send=accepted, edit_message=accepted), chat_id='123',
                config=StreamConsumerConfig(edit_interval=0.01, buffer_threshold=1),
                on_reply_snapshot=relay)
            worker = asyncio.create_task(consumer.run())
            try:
                consumer.on_delta('The first result is red apple. The next ')
                await asyncio.wait_for(first_sentence.wait(), 2)
                consumer.on_delta('result is green turtle. And ')
                await asyncio.wait_for(second_sentence.wait(), 2)
                consumer.on_delta('we are done.')
                consumer.finish()
                await asyncio.wait_for(worker, 2)
            finally:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)
        reply = ('The synthetic result is 123 seconds.' if live == 'uptime'
                 else 'The first result is red apple. The next result is green turtle. And we are done.' if streaming
                 else normal_reply if normal_text
                 else 'Verified by Hermes.')
        assert not bridge.complete_turn(user, 'old-call', text, reply, interrupted=False)
        assert bridge.complete_turn(user, call_generation, text, reply, interrupted=False)
        assert not bridge.complete_turn(user, call_generation, text, reply, interrupted=False)

    adapter._voice_input_callback = voice_input
    if not discord.opus.is_loaded():
        discord.opus.load_opus('libopus.so.0')
    writer = object.__new__(writer_type)
    writer.encoder = discord.opus.Encoder()
    writer.sequence = writer.timestamp = writer._incr_nonce = 0
    writer._connection = SimpleNamespace(ssrc=123, secret_key=bytes(32), dave_session=None,
        mode='aead_xchacha20_poly1305_rtpsize', send_packet=sent.append)

    async def peer(ws):
        assert ws.request.headers['api-key'] == 'test-key'
        session = json.loads(await ws.recv())['session']
        assert session['model'] == deployment
        assert session['audio']['output']['voice'] == 'ripple'
        assert session['delegation'] == {'type': 'client'}
        assert session['input'][:-1] == adapter._foundry_seed_history.return_value
        assert session['input'][-1]['role'] == 'developer' and 'Greet' in session['input'][-1]['content'][0]['text']
        instructions = session['instructions']
        for heading in ('Backchannel policy:', 'Interruption policy:', 'Delegation policy:',
                        'Backend tools:', 'Delegate to the backend when:', 'Do not delegate when:'):
            assert heading in instructions
        assert 'Delegate all substantive questions' not in instructions
        await ws.send(json.dumps({'type': 'session.started'}))
        replied = False
        card_code = None
        async for raw in ws:
            event = json.loads(raw)
            assert event['type'] != 'session.instructions.append', 'ordinary style changes belong to GPT-Live'
            if event['type'] == 'session.thinking.append':
                if event['content'] == 'Hermes started a tool.':
                    assert (progress or aside) and event['delegation_id'] == 'd-1'
                    tool_update_seen.set()
                    if aside:
                        await ws.send(json.dumps({'type': 'session.input_transcript.delta', 'start_ms': 3900,
                                                  'end_ms': 4100, 'delta': 'How’s it going?'}))
                        await ws.send(json.dumps({'type': 'session.output_transcript.delta', 'start_ms': 4200,
                                                  'end_ms': 4400, 'delta': 'Hermes started a tool.'}))
                        aside_seen.set()
                    continue
                assert progress and not periodic_reminder_seen.is_set()
                assert event['delegation_id'] == 'd-1'
                assert 'still working' in event['content']
                periodic_reminder_seen.set()
                continue
            if event['type'] == 'session.commentary.append':
                if streaming:
                    content = event['content']
                    assert event['delegation_id'] == 'd-1'
                    pending = bridge.pending_turn
                    if not first_sentence.is_set():
                        assert content == 'The first result is red apple.' and pending and not pending[2].done()
                        first_sentence.set()
                    elif not second_sentence.is_set():
                        assert content == ' The next result is green turtle.' and pending and not pending[2].done()
                        second_sentence.set()
                    else:
                        assert content == ' And we are done.'
                        delegation_reply.set()
                    continue
                if card and event['content'].startswith('Which marker?'):
                    card_code = event['content'].split('Answer ', 1)[1].split(',', 1)[0]
                    push([(b'\x00\x18' * 48 + b'\x00\xe8' * 48) * 20] * 4)
                    continue
                if event['content'] == 'Checking the test now.':
                    assert progress and event['delegation_id'] == 'd-1'
                    continue
                if event['delegation_id'] == 'correction':
                    assert ('Real-time Transport Protocol' if side_question else 'passed the correction') in event['content']
                    correction_seen.set()
                    continue
                if event['delegation_id'] == 'replacement':
                    assert ((replacing and 'Should I change' in event['content'])
                            or (slash_followup and 'commands' in event['content']))
                    correction_seen.set()
                    continue
                assert event['delegation_id'] == 'd-1'
                if normal_text:
                    from agent.redact import redact_for_egress

                    frame = event['content']
                    assert 0 < len(frame.encode('utf-8')) <= 500
                    assert secret not in frame
                    normal_frames.append(frame)
                    expected = redact_for_egress(normal_reply)
                    assert secret not in expected
                    assert expected.startswith(''.join(normal_frames))
                    if ''.join(normal_frames) == expected:
                        assert len(normal_frames) > 1
                        delegation_reply.set()
                    continue
                assert event['content'] == 'Verified by Hermes.'
                delegation_reply.set()
                continue
            if event['type'] == 'session.close':
                await ws.send(json.dumps({'type': 'session.closed', 'reason': 'client_request'}))
                break
            if event['type'] != 'session.input_audio.append':
                break
            pcm = base64.b64decode(event['audio'])
            wire.extend(pcm)
            if card_code and pcm.strip(b'\0'):
                await ws.send(json.dumps({'type': 'session.input_transcript.delta', 'start_ms': 3900,
                                          'end_ms': 4100, 'delta': f'Answer {card_code}: blue bicycle'}))
                await ws.send(json.dumps({'type': 'session.delegation.created', 'offset_ms': 4250,
                                          'delegation': {'id': 'voice-card', 'target': 'client'}}))
                card_code = None
            if barge and replied and b'\x00\x18' in pcm and not stop_seen.is_set():
                await ws.send(json.dumps({'type': 'session.input_transcript.delta', 'start_ms': 4700,
                                          'end_ms': 4900, 'delta': 'Stop talking.'}))
                # The provider yields directly, without calling the backend.
                stop_seen.set()
            elif barge and stop_seen.is_set() and not finish_barged_turn.is_set():
                # Provider idle PCM must not keep playback held indefinitely.
                await ws.send(json.dumps({'type': 'session.output_audio.delta',
                                          'delta': base64.b64encode(bytes(960)).decode()}))
            if not replied and pcm.strip(b'\0'):
                replied = True
                for side in ('input', 'output'):
                    await ws.send(json.dumps({'type': f'session.{side}_transcript.delta',
                                              'start_ms': 0, 'end_ms': 100, 'delta': 'blue bicycle'}))
                explicit = {'type': 'session.delegation.created', 'offset_ms': 2610,
                            'delegation': {'id': 'd-1', 'target': 'client'}}
                await ws.send(json.dumps({'type': 'session.input_transcript.delta',
                                          'start_ms': 2500, 'end_ms': 2600, 'delta': 'What did we decide'}))
                if not late_delegation:
                    await ws.send(json.dumps(explicit))
                await ws.send(json.dumps({'type': 'session.input_transcript.delta',
                                          'start_ms': 2600, 'end_ms': 2720, 'delta': ' earlier?'}))
                if late_delegation:
                    await ws.send(json.dumps({'type': 'session.output_transcript.delta', 'start_ms': 2750,
                                              'end_ms': 2850, 'delta': 'I’ll check.'}))
                    await async_wait_until(lambda: 'I’ll check.' in [f[2] for f in bridge.transcripts['output']], timeout=2)
                    assert not requests and not bridge.pending_turn
                await ws.send(json.dumps(explicit))
                await ws.send(json.dumps({'type': 'session.output_audio.delta',
                                          'delta': base64.b64encode(b'\x00\x20' * (24000 if barge else 4800)).decode()}))
                # Burst quiet PCM faster than Discord can consume it. The websocket must
                # survive a temporary backlog and drain a later spoken marker.
                for _ in range(0 if barge else 24):
                    await ws.send(json.dumps({'type': 'session.output_audio.delta',
                                              'delta': base64.b64encode(bytes(4800)).decode()}))
                if steering or side_question:
                    await handoff_started.wait()
                    await ws.send(json.dumps({'type': 'session.input_transcript.delta',
                                              'start_ms': 3900, 'end_ms': 4100,
                                              'delta': ('What does RTP stand for?' if side_question
                                                        else 'Actually, give me the short version.')}))
                    await ws.send(json.dumps({'type': 'session.delegation.created', 'offset_ms': 4250,
                                              'delegation': {'id': 'correction', 'target': 'client'}}))
                if style:
                    await handoff_started.wait()
                    await ws.send(json.dumps({'type': 'session.input_transcript.delta', 'start_ms': 3900,
                                              'end_ms': 4100, 'delta': 'Please speak slower.'}))
                    await ws.send(json.dumps({'type': 'session.output_transcript.delta', 'start_ms': 4200,
                                              'end_ms': 4400, 'delta': 'Of course, I’ll slow down.'}))
                    style_seen.set()
                if replacing or slash_followup:
                    await handoff_started.wait()
                    await ws.send(json.dumps({'type': 'session.input_transcript.delta', 'start_ms': 3900,
                                              'end_ms': 4100,
                                              'delta': '/stop' if slash_followup else 'What model is this?'}))
                    await ws.send(json.dumps({'type': 'session.delegation.created', 'offset_ms': 4250,
                                              'delegation': {'id': 'replacement', 'target': 'client'}}))

    async def exercise():
        audible_frames = 0
        latest = None

        async def playout():
            nonlocal audible_frames, latest
            while True:
                data = mixer.read()
                if data.strip(b'\0'):
                    # Mirror discord.py's player: GPT-Live speech arrives as plain PCM
                    # and is encoded and sent without a gateway loop hop.
                    assert not isinstance(data, frame_type)
                    latest = data
                    writer.send_audio_packet(data)
                    audible_frames += 1
                await asyncio.sleep(0.020)

        await bridge.begin(mixer, key)
        player = asyncio.create_task(playout())
        try:
            push([denied_pcm], uid=43)
            assert 43 not in receiver._decoders
            if live:
                prompt = 'Check Pi uptime' if live == 'uptime' else 'What is the test marker?'
                pcm = (await asyncio.to_thread(subprocess.run, ['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                      f'flite=text={prompt}:voice=slt', '-ar', '24000',
                      '-ac', '1', '-f', 's16le', '-'], check=True, capture_output=True)).stdout
                assert isinstance(pcm, bytes)
                source = upsample_24k_mono_to_48k_stereo(pcm)
            else:
                source = b'\x00\x20' * 1920 * 10
            for offset in range(0, len(source), 3840):
                push([source[offset:offset + 3840].ljust(3840, b'\0')])
                await asyncio.sleep(0.020)
            def transcripts():
                return {k: ''.join(x[2] for x in sorted(v)).lower() for k, v in bridge.transcripts.items()}

            def correct():
                pair = transcripts()
                if live == 'uptime':
                    spoken = pair['output'].replace('-', ' ').replace(' and ', ' ')
                    return ('uptime' in pair['input'] and 'seconds' in spoken
                            and ('123' in spoken or 'one hundred twenty three' in spoken))
                if live:
                    return 'marker' in pair['input'] and 'blue bicycle' in pair['output']
                return all('blue bicycle' in s for s in pair.values())

            try:
                async with asyncio.timeout(14):
                    while not (audible_frames >= (20 if live else 5)
                               and correct()):
                        await asyncio.sleep(0.025)
            except TimeoutError:
                print('Synthetic exchange:', transcripts(), 'handoffs:', len(requests),
                      'audio_packets:', audible_frames)
                raise
            if barge:
                await asyncio.wait_for(handoff_started.wait(), 2)
                assert latest is not None
                before_noise = mixer._exclusive_fence
                noise = b'\x00\x14' * 960 + b'\x00\xec' * 960
                push([noise] * 4)
                # Authorized mic energy alone is not an interruption. Wait until
                # GPT-Live has received the noisy burst and sent no caller words.
                await async_wait_until(lambda: wire.count(b'\x00\x14') >= 800, timeout=2)
                assert before_noise.current(), 'untranscribed mic noise paused Discord speech'
                already_pulled = mixer._exclusive_fence
                for _ in range(8):
                    push([b'\x00\x18' * 960 + b'\x00\xe8' * 960])
                    await asyncio.sleep(.02)
                await asyncio.wait_for(stop_seen.wait(), 2)
                assert already_pulled.current(), 'the bridge re-interpreted native GPT-Live turn-taking'
                assert bridge.pending_turn and not bridge.pending_turn[2].done()
                finish_barged_turn.set()
            await asyncio.sleep(0.6)  # Let the short reply finish draining before revocation.
            if not live:
                assert bridge.task is not None and not bridge.task.done(), 'PCM burst killed the call'
                await asyncio.wait_for(delegation_reply.wait(), 7 if progress else 2)
                assert requests == [(7, 42, 'What did we decide earlier?')]
                assert corrections == (['Actually, give me the short version.'] if steering else
                                       ['What does RTP stand for?'] if side_question else
                                       ['What model is this?'] if replacing else [])
            assert len(sent) == audible_frames and not sink  # No classic Hermes turn or TTS.
            if live == 'uptime':
                assert len(requests) == 1
            elif live:
                assert requests == [], 'A simple spoken response should stay with GPT-Live'
            if not live:
                assert b'\x00\x40' not in wire  # No denied PCM reached the wire.
            assert latest is not None
            if limited:
                # Keep speaking across the former fixed cutoff; then let the call go idle.
                for _ in range(5):
                    push([((b'\x00\x18' * 48 + b'\x00\xe8' * 48) * 20)] * 4)
                    await asyncio.sleep(.8)
                    assert not bridge.ended and not limit_warning.is_set()
                # Received silent mic frames are not caller activity either.
                push([bytes(3840)] * 4)
                await asyncio.wait_for(limit_warning.wait(), 4)
                assert bridge.task is not None
                push([bytes(3840)] * 4)
                await asyncio.wait_for(asyncio.shield(bridge.task), 3)
                return
            adapter._voice_input_authorizer.assert_called_once_with(7, 42)
            fence = mixer._exclusive_fence
            channel.members.append(other)  # Joining human immediately silences queued output.
            count = len(sent)
            assert latest and not mixer.read().strip(b'\0')
            assert len(sent) == count and (fence is None or not fence.current())
            print(f'{"Azure" if live else "Loopback"}: authorized PCM in; {count} audible SDK UDP packets; both transcripts verified; roster revokes')
        finally:
            player.cancel()
            await asyncio.gather(player, return_exceptions=True)
            await bridge.close()

    if live:
        await exercise()
    else:
        async with serve(peer, '127.0.0.1', 0) as server:
            bridge.url = f'ws://127.0.0.1:{next(iter(server.sockets)).getsockname()[1]}'
            await exercise()
    (trace,) = (tmp_path / 'voice-transcripts').glob('foundry-*.json')
    assert trace.stat().st_mode & 0o777 == 0o600
    saved = json.loads(trace.read_text())
    if progress or live == 'uptime':
        assert any(e['type'] == 'commentary_sent' and e['content'] == 'Checking the test now.' for e in saved['events'])
        assert any(e['type'] == 'thinking_sent' for e in saved['events'])
    if limited:
        assert saved['clean_close']
        assert any(e['type'] == 'idle_timeout' for e in saved['events'])
        # Both transcript streams post in-call, not at idle teardown.
        assert notices == [
            '🎙️ John: *blue bicycle*',
            '🤖 *blue bicycle*',
            '🎙️ John: *What did we decide earlier?*',
            'Voice will disconnect in about 1 second due to inactivity. Speak to stay connected.',
            'Voice disconnected due to inactivity.',
        ]
        assert [e['type'] for e in saved['events'] if e['type'].startswith('idle_')] == [
            'idle_warning_posted', 'idle_timeout', 'idle_disconnect_posted']
    if barge:
        assert any(e['type'] == 'input' and e['fragment'][2] == 'Stop talking.' for e in saved['events'])
        assert not any(e['type'].startswith('playback_') for e in saved['events'])
    if aside:
        assert any(e['type'] == 'thinking_sent' for e in saved['events'])
    if style:
        assert any(e['type'] == 'output' and 'slow down' in e['fragment'][2] for e in saved['events'])
    if card:
        assert any(e['type'] == 'spoken_clarify_answered' for e in saved['events'])
        assert not any(e['type'] == 'hermes_request_superseded' for e in saved['events'])
    for side in ('input', 'output'):
        assert any(e['type'] == side and e['fragment'][2] for e in saved['events'])
    if not live:
        sent = [e['content'] for e in saved['events'] if e['type'] == 'commentary_sent' and e['delegation_id'] == 'd-1']
        if normal_text:
            assert sent == normal_frames
        else:
            assert (' And we are done.' if streaming else 'Verified by Hermes.') in sent
