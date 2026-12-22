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

    def message(text, *, author=42, bot=False, card=False):
        return SimpleNamespace(content=text, author=SimpleNamespace(id=author, bot=bot),
                               is_system=lambda: False, webhook_id=None, interaction_metadata=None,
                               components=[object()] if card else [])

    async def history(*, limit):
        seen.append(limit)
        for msg in [message('ignore other bot', author=7, bot=True), message('ignore card', card=True),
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
async def test_dead_foundry_listener_disconnects_its_call(capture):
    from unittest.mock import AsyncMock

    adapter, receiver, _, _, _, _ = capture
    receiver._azure_gpt_live = True
    adapter._voice_live_calls = None
    adapter._on_voice_disconnect = None
    adapter.leave_voice_channel = AsyncMock()
    bridge = SimpleNamespace(ended=True, poll=AsyncMock(), close=AsyncMock())
    task = asyncio.create_task(adapter._voice_listen_loop(7, chained=bridge))
    adapter._voice_listen_tasks = {7: task}
    await asyncio.wait_for(task, 2)
    adapter.leave_voice_channel.assert_awaited_once_with(7)
    assert 7 not in adapter._voice_listen_tasks


def test_caption_requires_a_complete_timed_span_at_packet_handoff():
    from plugins.platforms.discord.voice.foundry_captions import PlaybackCaptions

    captions = PlaybackCaptions()
    captions.feed(0, 3840 * 4, 200, 280)
    first = (200, 240, 'The heard sentence.')
    cut = (240, 280, 'The unsent sentence.')
    captions.packet(0, 3840)
    assert captions.eligible([first, cut]) == []
    captions.packet(3840, 7680)
    assert captions.eligible([first, cut]) == [first]
    captions.feed(15360, 19200, None, None)
    captions.packet(15360, 19200)
    captions.feed(19200, 23040, 350, 370)
    captions.packet(19200, 23040)
    fresh = (350, 370, 'A fresh reply.')
    assert captions.eligible([first, cut, fresh]) == [first, fresh]


def test_untimed_caption_only_keeps_words_verified_in_packet_audio():
    from plugins.platforms.discord.voice.foundry_captions import PlaybackCaptions

    captions = PlaybackCaptions()
    first = (200, 400, ' Blue bicycle.')
    lost = (400, 600, ' Green turtle.')
    captions.confirm_transcript([first, lost], 'blue bicycle')
    assert captions.eligible([first, lost]) == [first]
    captions.confirm_transcript([lost], 'green')
    assert captions.eligible([first, lost]) == [first]
    captions.confirm_transcript([lost], 'green turtle')
    assert captions.eligible([first, lost]) == [first, lost]


def test_local_recognizer_reads_synthetic_packet_audio_without_a_wave_file():
    import shutil
    from plugins.platforms.discord.voice.foundry_captions import _MODEL, recognize_played_pcm

    if not shutil.which('ffmpeg') or not (_MODEL / 'en-us').is_dir():
        pytest.skip('local PocketSphinx model not installed')
    pcm = subprocess.check_output(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                                   'flite=text=hello world:voice=slt', '-ar', '48000', '-ac', '2', '-f', 's16le', '-'])
    assert recognize_played_pcm(bytes(19200) + pcm) == 'hello world'


def test_caption_alignment_handles_split_words_and_one_bad_word_without_inventing_the_cut_tail():
    from plugins.platforms.discord.voice.foundry_captions import PlaybackCaptions

    fragments = [(0, 100, 'We heard the sil'), (100, 200, 'ver mango'), (200, 300, ' today.'),
                 (300, 400, ' The story continued.')]
    captions = PlaybackCaptions()
    captions.confirm_transcript(fragments, 'we heard the silver mango yesterday')
    assert captions.eligible(fragments) == fragments[:2]


def test_readable_voice_notes_exclude_hermes_turns_and_never_promote_generated_tail():
    from plugins.platforms.discord.voice.foundry_captions import readable_voice_notes

    events = [
        {'type': 'input', 'fragment': (0, 200, ' Hello there.')},
        {'type': 'output', 'fragment': (300, 500, 'Hello world.')},
        {'type': 'output', 'fragment': (500, 700, ' Unsounded tail.')},
        {'type': 'input', 'fragment': (800, 900, ' Check uptime.')},
        {'type': 'dialogue_omit', 'side': 'input', 'fragment': (800, 900, ' Check uptime.')},
        {'type': 'output', 'fragment': (1000, 1200, 'One day.')},
        {'type': 'dialogue_omit', 'side': 'output', 'fragment': (1000, 1200, 'One day.')},
        {'type': 'settled_output', 'fragment': (300, 500, 'Hello world.')},
        {'type': 'settled_output', 'fragment': (1000, 1200, 'One day.')},
    ]
    assert readable_voice_notes(events) == [('Caller', 'Hello there.'), ('Clawsita', 'Hello world.')]



@pytest.mark.asyncio
async def test_transcript_post_uses_exact_channel_and_suppresses_notifications():
    from unittest.mock import AsyncMock
    from plugins.platforms.discord.voice import foundry_captions

    owner = SimpleNamespace(id=42)
    bot = SimpleNamespace(id=41)
    guild = SimpleNamespace(id=7, me=bot, get_member=lambda uid: owner if uid == 42 else None)
    perms = SimpleNamespace(view_channel=True, read_message_history=True, send_messages=True)
    channel = SimpleNamespace(id=555, guild=guild, permissions_for=lambda _: perms, send=AsyncMock())
    client = SimpleNamespace(get_channel=lambda _: channel)
    events = [{'type': 'input', 'fragment': (0, 100, 'Hello @everyone.')},
              {'type': 'output', 'fragment': (200, 300, 'Unplayed words.')}]
    publish = getattr(foundry_captions, 'publish_voice_transcript', None)
    assert publish is not None, 'expected a Discord transcript publisher'
    await publish(client, 7, 555, 42, events)
    channel.send.assert_awaited_once()
    args, kwargs = channel.send.await_args
    assert 'Caller:' in args[0] and 'Hello' in args[0] and 'Unplayed words' not in args[0]
    assert kwargs['silent'] and kwargs['suppress_embeds']
    assert kwargs['allowed_mentions'].to_dict()['parse'] == []
    await publish(client, 7, 556, 42, events)
    await publish(client, 8, 555, 42, events)
    await publish(client, 7, 555, 43, events)
    perms.view_channel = False
    await publish(client, 7, 555, 42, events)
    channel.send.assert_awaited_once()


def test_settled_caption_batch_waits_for_quiet_playout_and_never_reposts():
    from plugins.platforms.discord.voice import foundry_captions as captions

    cursor_cls = getattr(captions, 'SettledCaptionCursor', None)
    assert cursor_cls is not None, 'expected a per-exchange posting cursor'
    cursor = cursor_cls()
    heard = (200, 300, 'Hello there.')
    events = [{'type': 'input', 'fragment': (0, 100, 'Hello.')},
              {'type': 'output', 'fragment': heard}]
    assert cursor.take(events, [heard], quiet=False) is None
    assert cursor.take(events, [heard], quiet=True, busy=True) is None
    assert cursor.take(events, [], quiet=True) is None
    first = cursor.take(events, [heard], quiet=True)
    assert captions.readable_voice_notes(first) == [('Caller', 'Hello.'), ('Clawsita', 'Hello there.')]
    assert cursor.take(events, [heard], quiet=True) is None
    relayed = (600, 700, 'Task finished.')
    events += [{'type': 'input', 'fragment': (400, 500, 'Check uptime.')},
               {'type': 'dialogue_omit', 'side': 'input', 'fragment': (400, 500, 'Check uptime.')},
               {'type': 'output', 'fragment': relayed}, {'type': 'dialogue_omit', 'side': 'output', 'fragment': relayed}]
    assert cursor.take(events, [heard, relayed], quiet=True) is None
    next_reply = (800, 900, 'Goodbye.')
    events += [{'type': 'input', 'fragment': (750, 800, 'See you.')}, {'type': 'output', 'fragment': next_reply}]
    assert captions.readable_voice_notes(cursor.take(events, [heard, relayed, next_reply], quiet=True)) == [
        ('Caller', 'See you.'), ('Clawsita', 'Goodbye.')]


def test_caption_does_not_split_either_speaker_at_overlapping_provider_offsets():
    from plugins.platforms.discord.voice.foundry_captions import readable_voice_notes

    output = [(100, 200, 'Hello'), (200, 300, ' world.')]
    events = [{'type': 'input', 'fragment': (0, 100, 'Say it')},
              {'type': 'output', 'fragment': output[0]},
              {'type': 'input', 'fragment': (200, 300, ' again.')},
              {'type': 'output', 'fragment': output[1]}]
    events += [{'type': 'settled_output', 'fragment': part} for part in output]
    assert readable_voice_notes(events) == [('Caller', 'Say it again.'), ('Clawsita', 'Hello world.')]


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
    assert stream.snapshot('The first result is red apple. The next result is green turtle. And') == 'The next result is green turtle.'
    assert stream.remaining('The first result is red apple. The next result is green turtle. And we are done.') == 'And we are done.'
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
    pytest.param('recover', id='loopback-recover'),
    pytest.param('recover-late', id='loopback-recover-late'),
    pytest.param('progress', id='loopback-progress'),
    pytest.param('steer', id='loopback-steer'),
    pytest.param('replace', id='loopback-replace'),
    pytest.param('barge', id='loopback-barge'),
    pytest.param('aside', id='loopback-aside'),
    pytest.param('voice-style', id='loopback-voice-style'),
    pytest.param('voice-card', id='loopback-voice-card'),
    pytest.param('stream', id='loopback-stream-reply'),
    pytest.param('limit', id='loopback-idle'),
    pytest.param(True, marks=pytest.mark.live, id='azure'),
    pytest.param('uptime', marks=pytest.mark.live, id='azure-uptime')])
async def test_foundry_discord_audio(capture, monkeypatch, caplog, live, tmp_path):
    from unittest.mock import AsyncMock

    monkeypatch.setattr('hermes_constants.get_hermes_home', lambda: tmp_path)
    late = live == 'recover-late'
    recover = live in ('recover', 'recover-late')
    progress = live == 'progress'
    steering = live == 'steer'
    replacing = live == 'replace'
    barge = live == 'barge'
    aside = live == 'aside'
    style = live == 'voice-style'
    card = live == 'voice-card'
    streaming = live == 'stream'
    limited = live == 'limit'
    if recover:
        live = False
        monkeypatch.setattr(azure_gpt_live, 'PROMISE_QUIET', 0.15, raising=False)
    if progress:
        live = False
        monkeypatch.setattr(azure_gpt_live, 'FIRST_PROGRESS_SECONDS', 0.3, raising=False)
    if limited:
        monkeypatch.setattr(azure_gpt_live, 'IDLE_SECONDS', 3.5, raising=False)
        monkeypatch.setattr(azure_gpt_live, 'IDLE_WARNING_SECONDS', 1.0, raising=False)
    if steering or replacing or limited or barge or aside or style or card or streaming:
        live = False
    path = os.environ.get('FOUNDRY_LIVE_SMOKE_ENV')
    if live and not path:
        pytest.skip('set FOUNDRY_LIVE_SMOKE_ENV explicitly for the bounded Azure test')
    key = dotenv_values(Path(path), interpolate=False).get(azure_gpt_live.KEY) if live and path else 'test-key'
    assert key, 'Foundry API key not configured'
    monkeypatch.setattr('speech.voice.live_policy.voice_section', lambda: {'gpt_live': {'voice': 'ripple'}})
    adapter, receiver, _, push, sink, _ = capture
    adapter._voice_reply_mutes = {}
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
    mixer = VoiceMixer()
    adapter._voice_mixers = {7: mixer}
    adapter._is_allowed_user = lambda *a, **kw: True
    adapter._voice_input_authorizer = lambda *a: True
    bridge.enable_capture()
    denied_pcm = b'\x00\x40' * 1920
    push([denied_pcm], uid=42)  # Before the call has a grant.
    assert not receiver._decoders
    wire = bytearray()
    sent = []
    delegation_reply = asyncio.Event()
    handoff_started = asyncio.Event()
    progress_seen = asyncio.Event()
    correction_seen = asyncio.Event()
    stop_seen = asyncio.Event()
    aside_seen = asyncio.Event()
    style_seen = asyncio.Event()
    first_sentence = asyncio.Event()
    second_sentence = asyncio.Event()
    finish_barged_turn = asyncio.Event()
    limit_warning = asyncio.Event()
    caplog.set_level('DEBUG', logger=azure_gpt_live.__name__)
    requests = []
    corrections = []

    def steer(guild, user, generation, original, correction):
        assert (guild, user, original) == (7, 42, 'What did we decide earlier?')
        assert generation == bridge.capture_generation
        corrections.append(correction)
        return True

    adapter._foundry_steer_callback = steer

    async def voice_input(guild, user, text, *, consult, call_generation, capture_is_current):
        requests.append((guild, user, text))
        assert consult and capture_is_current()
        handoff_started.set()
        if replacing:
            if len(requests) == 2:
                assert not bridge.complete_turn(user, call_generation, 'What did we decide earlier?',
                                                'Stale reply.', interrupted=False)
                assert bridge.complete_turn(user, call_generation, text, 'Verified by Hermes.', interrupted=False)
            return
        if progress or live == 'uptime':
            assert bridge.queue_turn_update(user, call_generation, text, 'commentary', 'Checking the test now.')
            assert bridge.queue_turn_update(user, call_generation, text, 'thinking', 'Hermes started a tool.')
            assert not bridge.queue_turn_update(user, 'old-call', text, 'commentary', 'Stale update.')
        if progress:
            await asyncio.wait_for(progress_seen.wait(), 2)
        if steering:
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
        if late:
            from tests.waiting import async_wait_until
            await async_wait_until(lambda: 'Foundry late delegation joined recovered request' in caplog.text)
        reply = ('The synthetic result is 123 seconds.' if live == 'uptime'
                 else 'The first result is red apple. The next result is green turtle. And we are done.' if streaming
                 else 'Verified by Hermes.')
        assert not bridge.complete_turn(user, 'old-call', text, reply, interrupted=False)
        assert bridge.complete_turn(user, call_generation, text, reply, interrupted=False)
        assert not bridge.complete_turn(user, call_generation, text, reply, interrupted=False)

    adapter._voice_input_callback = voice_input
    if not discord.opus.is_loaded():
        discord.opus.load_opus('libopus.so.0')
    writer = object.__new__(FencedVoiceClient)
    writer.sequence = writer.timestamp = writer._incr_nonce = 0
    writer._connection = SimpleNamespace(ssrc=123, secret_key=bytes(32), dave_session=None,
        mode='aead_xchacha20_poly1305_rtpsize', send_packet=sent.append)

    async def peer(ws):
        assert ws.request.headers['api-key'] == 'test-key'
        session = json.loads(await ws.recv())['session']
        assert session['model'] == deployment
        assert session['audio']['output']['voice'] == 'ripple'
        assert session['delegation'] == {'type': 'client'}
        assert session['input'] == adapter._foundry_seed_history.return_value
        instructions = session['instructions']
        for heading in ('Backchannel policy:', 'Interruption policy:', 'Delegation policy:',
                        'Backend tools:', 'Delegate to the backend when:', 'Do not delegate when:'):
            assert heading in instructions
        assert 'Delegate all substantive questions' not in instructions
        await ws.send(json.dumps({'type': 'session.started'}))
        replied = False
        async for raw in ws:
            event = json.loads(raw)
            if event['type'] == 'session.instructions.append':
                assert style and event['delegation_id'] is None
                assert event['content'] == 'Use a slower, unhurried speaking pace for the rest of this call.'
                await ws.send(json.dumps({'type': 'session.instructions.appended', 'client_event_id': event['event_id']}))
                style_seen.set()
                continue
            if event['type'] == 'session.thinking.append':
                if event['content'] == 'Hermes started a tool.':
                    assert (progress or aside) and event['delegation_id'] == 'd-1'
                    continue
                assert progress and not progress_seen.is_set()
                assert event['delegation_id'] == 'd-1'
                assert 'still working' in event['content']
                progress_seen.set()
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
                        assert content == 'The next result is green turtle.' and pending and not pending[2].done()
                        second_sentence.set()
                    else:
                        assert content == 'And we are done.'
                        delegation_reply.set()
                    continue
                if card and event['content'].startswith('Which marker?'):
                    code = event['content'].split('Answer ', 1)[1].split(',', 1)[0]
                    await ws.send(json.dumps({'type': 'session.input_transcript.delta', 'start_ms': 3900,
                                              'end_ms': 4100, 'delta': f'Answer {code}: blue bicycle'}))
                    await ws.send(json.dumps({'type': 'session.delegation.created', 'offset_ms': 4250,
                                              'delegation': {'id': 'voice-card', 'target': 'client'}}))
                    continue
                if aside and event['content'] == 'Hermes is still working. Hermes started a tool.':
                    assert event['delegation_id'] == 'd-1'
                    aside_seen.set()
                    continue
                if event['content'] == 'Checking the test now.':
                    assert progress and event['delegation_id'] == 'd-1'
                    continue
                if limited and event['delegation_id'] is None:
                    assert 'inactivity' in event['content']
                    limit_warning.set()
                    continue
                if event['delegation_id'] == 'correction':
                    assert steering and 'passed the correction' in event['content']
                    correction_seen.set()
                    continue
                assert event['delegation_id'] == ('replacement' if replacing else 'd-1' if late or not recover else None)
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
            if barge and replied and b'\x00\x18' in pcm and not stop_seen.is_set():
                await ws.send(json.dumps({'type': 'session.input_transcript.delta', 'start_ms': 4700,
                                          'end_ms': 4900, 'delta': 'Stop talking.'}))
                await ws.send(json.dumps({'type': 'session.delegation.created', 'offset_ms': 5000,
                                          'delegation': {'id': 'spoken-stop', 'target': 'client'}}))
                await ws.send(json.dumps({'type': 'session.output_audio.delta',
                                          'delta': base64.b64encode(b'\x00\x20' * 4800).decode()}))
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
                if not recover:
                    await ws.send(json.dumps(explicit))
                await ws.send(json.dumps({'type': 'session.input_transcript.delta',
                                          'start_ms': 2600, 'end_ms': 2720, 'delta': ' earlier?'}))
                if recover:
                    await ws.send(json.dumps({'type': 'session.output_transcript.delta',
                                              'start_ms': 2750, 'end_ms': 2850, 'delta': 'I’ll check.'}))
                else:
                    await ws.send(json.dumps(explicit))
                await ws.send(json.dumps({'type': 'session.output_audio.delta',
                                          'delta': base64.b64encode(b'\x00\x20' * (24000 if barge else 4800)).decode()}))
                # Burst quiet PCM faster than Discord can consume it. The websocket must
                # survive a temporary backlog and drain a later spoken marker.
                for _ in range(0 if barge else 24):
                    await ws.send(json.dumps({'type': 'session.output_audio.delta',
                                              'delta': base64.b64encode(bytes(4800)).decode()}))
                if late:
                    await handoff_started.wait()
                    await ws.send(json.dumps(explicit))
                if steering:
                    await handoff_started.wait()
                    await ws.send(json.dumps({'type': 'session.input_transcript.delta',
                                              'start_ms': 3900, 'end_ms': 4100,
                                              'delta': 'Actually, give me the short version.'}))
                    await ws.send(json.dumps({'type': 'session.delegation.created', 'offset_ms': 4250,
                                              'delegation': {'id': 'correction', 'target': 'client'}}))
                if aside:
                    await handoff_started.wait()
                    await ws.send(json.dumps({'type': 'session.input_transcript.delta', 'start_ms': 3900,
                                              'end_ms': 4100, 'delta': 'How’s it going?'}))
                    await ws.send(json.dumps({'type': 'session.delegation.created', 'offset_ms': 4250,
                                              'delegation': {'id': 'aside', 'target': 'client'}}))
                if style:
                    await handoff_started.wait()
                    await ws.send(json.dumps({'type': 'session.input_transcript.delta', 'start_ms': 3900,
                                              'end_ms': 4100, 'delta': 'Please speak slower.'}))
                    await ws.send(json.dumps({'type': 'session.delegation.created', 'offset_ms': 4250,
                                              'delegation': {'id': 'style', 'target': 'client'}}))
                if replacing:
                    await handoff_started.wait()
                    await ws.send(json.dumps({'type': 'session.input_transcript.delta', 'start_ms': 3900,
                                              'end_ms': 4100, 'delta': 'What model is this?'}))
                    await ws.send(json.dumps({'type': 'session.delegation.created', 'offset_ms': 4250,
                                              'delegation': {'id': 'replacement', 'target': 'client'}}))

    async def exercise():
        audible_frames = 0
        latest = None

        async def playout():
            nonlocal audible_frames, latest
            while True:
                data = mixer.read()
                if isinstance(data, FencedPCM) and data.strip(b'\0'):
                    latest = data
                    await writer._send_fenced(data, time.monotonic() + 0.25)
                    audible_frames += 1
                await asyncio.sleep(0.020)

        await bridge.begin(mixer, key)
        player = asyncio.create_task(playout())
        try:
            push([denied_pcm], uid=43)
            assert 43 not in receiver._decoders
            if live:
                prompt = 'Check Pi uptime' if live == 'uptime' else 'What is the test marker?'
                pcm = subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i',
                      f'flite=text={prompt}:voice=slt', '-ar', '24000',
                      '-ac', '1', '-f', 's16le', '-'], check=True, capture_output=True).stdout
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
                already_pulled = latest
                for _ in range(8):
                    push([b'\x00\x18' * 960 + b'\x00\xe8' * 960])
                    await asyncio.sleep(.02)
                await asyncio.wait_for(stop_seen.wait(), 2)
                assert not already_pulled.fence.current(), 'speech did not invalidate a pulled Discord frame'
                before = len(sent)
                await writer._send_fenced(already_pulled, time.monotonic() + 0.25)
                await asyncio.sleep(.9)
                assert len(sent) == before, 'stale audio returned after spoken stop'
                assert bridge.pending_turn and not bridge.pending_turn[2].done()
                finish_barged_turn.set()
            await asyncio.sleep(0.6)  # Let the short reply finish draining before revocation.
            if not live:
                assert bridge.task is not None and not bridge.task.done(), 'PCM burst killed the call'
                await asyncio.wait_for(delegation_reply.wait(), 2)
                assert requests == [(7, 42, 'What did we decide earlier?')] + (
                    [(7, 42, 'What model is this?')] if replacing else [])
                assert corrections == (['Actually, give me the short version.'] if steering else [])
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
            channel.members.append(other)  # Joining human immediately fences queued output.
            count = len(sent)
            await writer._send_fenced(latest, time.monotonic() + 0.25)
            assert len(sent) == count and not latest.fence.current()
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
    if barge:
        cut = next(e for e in saved['events'] if e['type'] == 'playback_cut')
        assert cut['sent_frames'] >= 5 and cut['discarded_bytes'] > 0
        assert any(e['type'] == 'spoken_stop' for e in saved['events'])
        released = next(e for e in saved['events'] if e['type'] == 'playback_released' and e['confirmed'])
        assert released['elapsed_ms'] < next(e for e in saved['events'] if e['type'] == 'hermes_reply_ready')['elapsed_ms']
    if aside:
        assert any(e['type'] == 'progress_aside' for e in saved['events'])
        assert not any(e['type'] == 'hermes_request_superseded' for e in saved['events'])
    if style:
        assert any(e['type'] == 'voice_style_applied' for e in saved['events'])
        assert not any(e['type'] == 'hermes_request_superseded' for e in saved['events'])
    if card:
        assert any(e['type'] == 'spoken_clarify_answered' for e in saved['events'])
        assert not any(e['type'] == 'hermes_request_superseded' for e in saved['events'])
    for side, fragments in bridge.transcripts.items():
        assert fragments
        assert [tuple(e['fragment']) for e in saved['events'] if e['type'] == side] == fragments
    if not live:
        assert any(e['type'] == 'commentary_sent' and e['content'] == ('And we are done.' if streaming else 'Verified by Hermes.')
                   for e in saved['events'])
