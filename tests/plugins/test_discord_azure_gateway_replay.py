"""Exercise the normal Discord gateway join with simulated Discord and Azure transports."""
import asyncio
import base64
import json
import math
import re
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import discord
import pytest
from nacl.secret import Aead
from websockets.asyncio.server import serve

from gateway.config import Platform, PlatformConfig
from gateway.platforms.event import MessageEvent, MessageType
from gateway.platforms.base import SessionSource
from plugins.platforms.discord.adapter import DiscordAdapter, _voice_mixer_module
from plugins.platforms.discord.voice import azure_gpt_live
from tests.gateway.test_voice_command import _make_runner


@pytest.mark.asyncio
@pytest.mark.parametrize('scenario', ['captions', 'delegated-captions', 'approval', 'denial', 'clarification'])
async def test_gateway_join_replays_voice(monkeypatch, tmp_path, scenario):
    monkeypatch.syspath_prepend(str(Path(azure_gpt_live.__file__).resolve().parents[2]))
    vm = _voice_mixer_module()
    assert vm.__name__ == 'voice_mixer', 'replay must use the installed plugin import style'
    monkeypatch.setattr(azure_gpt_live.idle, 'IDLE_SECONDS', 5 if scenario == 'captions' else 30)
    monkeypatch.setattr(azure_gpt_live.idle, 'IDLE_WARNING_SECONDS', 1)
    monkeypatch.setattr(azure_gpt_live, 'load_key', lambda: 'synthetic')
    monkeypatch.setattr('hermes_constants.get_hermes_home', lambda: tmp_path)
    if not discord.opus.is_loaded():
        discord.opus.load_opus('libopus.so.0')

    runner = _make_runner(tmp_path)
    adapter = DiscordAdapter(PlatformConfig(extra={'azure_gpt_live': {'enabled': True,
        'endpoint': 'https://test-resource.openai.azure.com', 'deployment': 'synthetic'}}))
    runner.adapters[Platform.DISCORD] = adapter
    adapter._allowed_user_ids = {'42'}
    monkeypatch.setattr(adapter, '_refresh_live_gates', lambda: None)
    # The replay isolates the account/session store; real join, binding, capture, and idle logic run.
    monkeypatch.setattr(runner, '_canonicalize', lambda source, **_: source)
    monkeypatch.setattr(runner, '_is_user_authorized_for_source', lambda source: source.user_id in adapter._allowed_user_ids)
    adapter.set_authorization_check(lambda uid, *_args, **_kw: uid in adapter._allowed_user_ids)

    key = bytes(32)
    cipher = Aead(key)
    encoder = discord.opus.Encoder()
    sent = []
    posted = []
    caption_messages = {}
    caption_attempts = []
    edited = []
    cards = []
    mic = []
    commentary = []
    listening = asyncio.Event()
    mixer_ready_to_read = asyncio.Event()
    mixer_ready_to_read.set()
    left = asyncio.Event()
    caption = asyncio.Event()
    provider_closed = asyncio.Event()
    peer_ready = asyncio.Future()
    received_mic = asyncio.Event()
    listeners = []
    connected = SimpleNamespace(ongoing=True)
    permissions = SimpleNamespace(view_channel=True, read_message_history=True, send_messages=True)
    owner = SimpleNamespace(id=42, display_name='Replay Caller', bot=False)
    guild = SimpleNamespace(id=7, name='Replay Guild', me=SimpleNamespace(id=99),
                            get_member=lambda uid: owner if uid == 42 else None)
    room = SimpleNamespace(id=22, name='Replay Voice', guild=guild, members=[owner], voice_states={42: object()})
    owner.voice = SimpleNamespace(channel=room)

    async def edit_card(**kwargs):
        return None

    async def send_text(text=None, **kwargs):
        if text is None:
            cards.append(kwargs)
            return SimpleNamespace(id=2000 + len(cards), edit=edit_card)
        assert kwargs['silent'] and not kwargs['allowed_mentions'].everyone
        nonce = kwargs.get('nonce')
        if nonce:
            caption_attempts.append(nonce)
            if nonce in caption_messages:
                caption.set()
                return caption_messages[nonce]
        posted.append(text)
        index = len(posted) - 1

        async def edit(*, content, allowed_mentions):
            assert not allowed_mentions.everyone and not allowed_mentions.users
            posted[index] = content
            edited.append(index)

        message = SimpleNamespace(id=1001 + index, content=text, edit=edit)
        if text.startswith(('🎙️ ', '*')):
            assert nonce
            caption_messages[nonce] = message
            if scenario == 'captions' and len(caption_attempts) == 1:
                raise TimeoutError('synthetic lost Discord response after accepting caption')
            caption.set()
        return message

    async def history(**kwargs):
        for item in ():
            yield item

    text = SimpleNamespace(id=123, guild=guild, permissions_for=lambda _: permissions,
                           send=send_text, history=history)
    adapter._client = SimpleNamespace(user=guild.me, get_channel=lambda cid: text if cid == 123 else None,
                                      get_guild=lambda gid: guild if gid == 7 else None)

    def init_voice(vc, _, target):
        async def speak(state):
            assert state in (discord.SpeakingState.voice, discord.SpeakingState.none)

        vc.channel = target
        vc.sequence = vc.timestamp = vc._incr_nonce = 0
        vc.encoder = discord.opus.Encoder()
        vc._connection = SimpleNamespace(ws=SimpleNamespace(_hook=None, speak=speak), hook=None, socket=object(),
            ssrc=99, secret_key=key, dave_session=None, mode='aead_xchacha20_poly1305_rtpsize',
            add_socket_listener=listeners.append, remove_socket_listener=listeners.remove, send_packet=sent.append)
        vc.is_connected = lambda: connected.ongoing
        vc.is_playing = lambda: hasattr(vc, 'replay_mixer')
        vc.play = lambda mixer, **_: setattr(vc, 'replay_mixer', mixer)
        vc.stop = lambda: vc.replay_mixer.cleanup()

        async def disconnect(**_):
            connected.ongoing = False
            left.set()

        vc.disconnect = disconnect

    monkeypatch.setattr(vm.fenced_playout.FencedVoiceClient, '__init__', init_voice)

    async def connect(*, cls):
        vc = cls(adapter._client, room)
        await vc._connection.hook(vc._connection.ws, {'op': 5, 'd': {'user_id': '42', 'ssrc': 42}})
        await vc._connection.hook(vc._connection.ws, {'op': 5, 'd': {'user_id': '43', 'ssrc': 43}})
        return vc

    room.connect = connect

    async def peer(ws):
        start = json.loads(await ws.recv())
        assert start['type'] == 'session.start' and start['session']['model'] == 'synthetic'
        await ws.send(json.dumps({'type': 'session.started'}))
        peer_ready.set_result(ws)
        async for message in ws:
            event = json.loads(message)
            if event['type'] == 'session.input_audio.append' and base64.b64decode(event['audio']).strip(b'\0'):
                mic.append(event)
                received_mic.set()
            if event['type'] == 'session.commentary.append':
                commentary.append(event['content'])
            if event['type'] == 'session.close':
                await ws.send(json.dumps({'type': 'session.closed'}))
                provider_closed.set()
                return

    async def play(vc):
        while connected.ongoing:
            await mixer_ready_to_read.wait()
            frame = vc.replay_mixer.read()
            # Like discord.py's player: fenced frames hop to the loop, plain PCM
            # (GPT-Live speech) is sent directly.
            if isinstance(frame, vm.FencedPCM):
                await vc._send_fenced(frame, time.monotonic() + 0.25)
            elif frame.strip(b'\0'):
                vc.send_audio_packet(frame)
            if frame.strip(b'\0'):
                listening.set()
            await asyncio.sleep(.02)

    async def wait_for(predicate):
        async with asyncio.timeout(3):
            while not predicate():
                await asyncio.sleep(.01)

    seq = 0
    pulse = (b'\x00\x18' * 48 + b'\x00\xe8' * 48) * 20

    async def speak_input(count=9, ssrc=42):
        nonlocal seq
        for _ in range(count):
            seq += 1
            nonce = struct.pack('>I', seq)
            header = struct.pack('>BBHII', 0x80, 0x78, seq, seq * 960, ssrc)
            opus = encoder.encode(pulse, 960)
            listeners[0](header + cipher.encrypt(opus, header, nonce + bytes(20)).ciphertext + nonce)
            await asyncio.sleep(.02)

    async def words(ws, side, begin, body):
        await ws.send(json.dumps({'type': f'session.{side}_transcript.delta', 'start_ms': begin,
                                  'end_ms': begin + 400, 'delta': body}))

    # ~1.2 s of voiced 24 kHz PCM16, the length of a spoken "hello world"; the replay checks delivery, not words.
    say = b''.join(struct.pack('<h', int(4000 * math.sin(2 * math.pi * 220 * n / 24000))) for n in range(29640))

    async def audio(ws, samples):
        for i in range(0, len(samples), 4800):
            await ws.send(json.dumps({'type': 'session.output_audio.delta',
                                      'delta': base64.b64encode(samples[i:i+4800]).decode()}))

    event = MessageEvent(text='/voice join', message_type=MessageType.TEXT,
                         source=SessionSource(platform=Platform.DISCORD, chat_id='123', thread_id='123',
                                              chat_type='thread', user_id='42'))
    event.raw_message = SimpleNamespace(guild_id=7, guild=guild)
    async with serve(peer, '127.0.0.1', 0) as server:
        url = f'ws://127.0.0.1:{next(iter(server.sockets)).getsockname()[1]}'
        monkeypatch.setattr(azure_gpt_live, 'azure_connection', lambda _: (url, 'synthetic'))
        answer = await runner._handle_voice_command(event)
        assert 'Foundry GPT-Live' in answer, answer
        assert adapter._voice_text_channels == {7: 123}
        vc = adapter._voice_clients[7]
        ws = await peer_ready
        playback = asyncio.create_task(play(vc))
        try:
            if scenario != 'captions':
                async def utterance(index, phrase, *, voiced=True):
                    if voiced:
                        await speak_input()
                    offset = index * 2000
                    await words(ws, 'input', offset - 400, phrase)
                    await ws.send(json.dumps({'type': 'session.delegation.created', 'offset_ms': offset,
                                              'delegation': {'id': f'card-{index}', 'target': 'client'}}))

                bridge = adapter._voice_receivers[7]._foundry_input
                if scenario == 'delegated-captions':
                    from gateway.run_turn_runner import TurnRunner
                    from gateway.turn_context import TurnContext

                    request = 'Check the fixture.'
                    interim_text = 'I will check that.'
                    result = 'The full Hermes result is a synthetic detail.'
                    finished = asyncio.Event()

                    async def scripted_turn(event):
                        assert event.text == request and not event.voice_text_mirror
                        ctx = TurnContext(source=event.source, _loop_for_step=asyncio.get_running_loop())
                        runner._voice_consult_mark_turn(ctx, event.message_type, call_event=event)
                        consumer, deltas, interim, wants_interim = TurnRunner(runner, ctx)._setup_stream_consumer('discord')
                        assert consumer is None and deltas is None and wants_interim
                        await asyncio.to_thread(interim, '<think>Do not relay</think>' + interim_text)
                        await wait_for(lambda: commentary == [interim_text])
                        reply = await runner._hmwa_deliver_turn_response(
                            event, event.source, SimpleNamespace(session_id='replay'), 'replay', 1,
                            {}, [], 'Do not relay public layout. ' + result, '', False, voice_response=result,
                        )
                        assert reply is None
                        finished.set()

                    monkeypatch.setattr(adapter, 'handle_message', scripted_turn)
                    await utterance(1, request)
                    await asyncio.wait_for(finished.wait(), 4)
                    await wait_for(lambda: len(commentary) == 2)
                    assert result in commentary[1]
                    assert 'Do not relay' not in commentary[1]
                    # The provider transcribes the words it generated, not the full Hermes text.
                    await words(ws, 'output', 3200, 'Fixture looks fine.')
                    await wait_for(lambda: len(posted) >= 2)
                    assert posted == ['🎙️ Replay Caller: *Check the fixture.*', '🤖 *Fixture looks fine.*']
                    return
                await _replay_native_card(monkeypatch, scenario, runner, adapter, bridge, cards,
                                          commentary, mic, utterance, speak_input, wait_for)
                return
            await speak_input()
            await asyncio.wait_for(received_mic.wait(), 2)
            await words(ws, 'output', 0, '.')  # No existing caption to punctuate.
            await words(ws, 'input', 50, 'Say the')
            await asyncio.wait_for(caption.wait(), 3)
            assert len(caption_attempts) == 2 and caption_attempts[0] == caption_attempts[1]
            mixer_ready_to_read.clear()
            # A bounded provider burst can fill the old 2s playback queue. It
            # must not conceal the transcript behind it while Discord is paused.
            await audio(ws, bytes(48_000 * 11 // 5))
            await words(ws, 'output', 1000, 'Hello world')
            try:
                await wait_for(lambda: '🤖 *Hello world*' in posted)
            except TimeoutError:
                if playback.done():
                    await playback
                pytest.fail(f'No caption after {len(sent)} packet handoffs; posts={posted!r}')
            finally:
                mixer_ready_to_read.set()
            await audio(ws, say + bytes(19200))  # Close the final partial Discord frame, as Azure's silence does.
            assert posted == ['🎙️ Replay Caller: *Say the*', '🤖 *Hello world*']
            await words(ws, 'input', 1349, ' marker.')  # 899 ms after caller's previous end.
            await words(ws, 'output', 1200, '.')  # Overlaps the first output fragment.
            await wait_for(lambda: sorted(edited) == [0, 1])
            assert posted == ['🎙️ Replay Caller: *Say the marker.*', '🤖 *Hello world.*']

            await asyncio.wait_for(listening.wait(), 4)
            listening.clear()
            await audio(ws, say * 2)
            await asyncio.wait_for(listening.wait(), 2)
            old = vc.replay_mixer._exclusive_fence
            await speak_input()
            assert old.current(), 'untranscribed mic energy cut Discord speech'
            await words(ws, 'input', 3749, 'Stop talking.')  # Exactly 2 s after the caller's prior end.
            await wait_for(lambda: any('Stop talking.' in item for item in posted))
            assert old.current(), 'a provider transcript must not revoke the Discord packet fence'

            await asyncio.wait_for(left.wait(), 7)
            assert provider_closed.is_set() and not adapter._voice_clients and not listeners
            assert runner._voice_mode['discord:123'] == 'off'
            assert posted[2:] == ['🎙️ Replay Caller: *Stop talking.*',
                                  'Voice will disconnect in about 1 second due to inactivity. Speak to stay connected.',
                                  'Voice disconnected due to inactivity.']
            (trace,) = (tmp_path / 'voice-transcripts').glob('foundry-*.json')
            saved = json.loads(trace.read_text())
            assert saved['clean_close']
            delivery = [e['type'] for e in saved['events'] if e['type'] in {
                'transcript_posted', 'playback_cut', 'idle_warning_posted', 'idle_timeout', 'idle_disconnect_posted',
            }]
            assert delivery.count('transcript_posted') == 3 and 'playback_cut' not in delivery
            assert delivery[-3:] == ['idle_warning_posted', 'idle_timeout', 'idle_disconnect_posted']
        finally:
            playback.cancel()
            await asyncio.gather(playback, return_exceptions=True)
            if adapter._voice_clients:
                await adapter.leave_voice_channel(7)


async def _replay_native_card(monkeypatch, scenario, runner, adapter, bridge, cards,
                              commentary, mic, utterance, speak_input, wait_for):
    from approval import clarify_gateway, gate
    from approval.gateway_wait import _ApprovalEntry
    from gateway.run_turn_runner import TurnRunner
    from gateway.turn_context import TurnContext

    approval = scenario in {'approval', 'denial'}
    denial = scenario == 'denial'
    session = 'replay-card'
    request = 'Check the inert fixture.'
    authority = {'requester_id': '42', 'approvers': [], 'chat_type': 'thread'}
    record = other = None
    dispatches = []
    handled = asyncio.Event()
    parsed = asyncio.Queue()
    real_parse = azure_gpt_live.delegation_request
    turn = None

    def observe_parse(*args):
        # Witness the end of settlement without substituting the parser or either resolver.
        request = real_parse(*args)
        parsed.put_nowait(request)
        return request

    async def inert_turn(event):
        # Boundary: the ordinary gateway voice event reaches the inbound adapter. Replace
        # the model/tool turn only, using real pending records that cannot run anything.
        nonlocal record, other, turn
        dispatches.append(event.text)
        if event.text != request:
            return
        assert event.voice_consult and not event.allow_gateway_control
        assert (event.source.user_id, event.source.chat_id) == ('42', '123')
        assert event._voice_call_generation == adapter.voice_call_generation(7)
        ctx = TurnContext(source=event.source, session_key=session, _status_chat_id='123',
                          _status_adapter_pinned=adapter, _loop_for_step=asyncio.get_running_loop())
        runner._voice_consult_mark_turn(ctx, event.message_type, call_event=event)
        turn = TurnRunner(runner, ctx)
        if approval:
            command = 'Inert approval record (not executable)'
            record = _ApprovalEntry({'request_id': 'exact-card', 'command': command})
            other = _ApprovalEntry({'request_id': 'neighbor-card', 'command': command})
            record.authority = other.authority = authority
            if denial:
                # This caller may speak and deny, but the native entry requires an
                # explicit approver for any positive decision.
                record.authority = {**authority, 'approvers_only': True}
            monkeypatch.setitem(gate._gateway_queues, session, [other, record])
        else:
            question = 'Which marker belongs in the fixture?'
            record = clarify_gateway.register('exact-card', session, question, ['Blue', 'Green'], authority=authority)
            other = clarify_gateway.register('neighbor-card', session, question, ['Blue', 'Green'], authority=authority)
        await post_card(turn, record)
        handled.set()

    async def post_card(turn, record):
        if isinstance(record, _ApprovalEntry):
            await asyncio.to_thread(turn._render_approval_sync, {
                **record.data, 'allow_permanent': False, 'allow_session': False,
            })
        else:
            result = await turn._send_shared_clarify(
                record, chat_id='123', question=record.question, choices=record.choices,
                clarify_id=record.clarify_id, session_key=session)
            assert result.success, result.error

    def card_answer(index):
        if approval:
            code = cards[index]['embed'].footer.text.removesuffix('.').split(' followed by ')[1]
            assert code not in commentary[index]
            action = 'Deny' if denial else 'Approve once'
            return code, f'{action}, {code}.'
        match = re.search(r'Answer ([a-z ]+), then your answer', commentary[index])
        assert match is not None
        code = match[1]
        return code, f'Answer {code}, 2'

    async def delegate(index, phrase, **kwargs):
        await utterance(index, phrase, **kwargs)
        assert await asyncio.wait_for(parsed.get(), 3) == phrase

    monkeypatch.setattr(azure_gpt_live.binding, 'delegation_request', observe_parse)
    monkeypatch.setattr(adapter, 'handle_message', inert_turn)
    try:
        await delegate(1, request)
        await asyncio.wait_for(handled.wait(), 3)
        await wait_for(lambda: commentary)
        assert len(cards) == 1 and record is not None and other is not None and turn is not None
        if isinstance(record, _ApprovalEntry):
            assert record.data['command'] in cards[0]['content']
        else:
            assert record.question in cards[0]['content']
        code, answer = card_answer(0)
        assert not other.event.is_set()

        # Wrong caller's real RTP is rejected. A provider-only transcript after the card
        # was delivered must not borrow the owner's earlier (pre-card) mic activity.
        before = len(mic)
        await speak_input(ssrc=43)
        await delegate(2, answer, voiced=False)
        assert len(mic) == before
        assert not record.event.is_set(), 'provider-only transcript settled a card without fresh owner audio'

        invalid = ['Yes.', answer.replace(code, 'wrong code')]
        if approval:
            invalid.append(f'Approve always, {code}.')
        if denial:
            invalid.append(f'Approve once, {code}.')
        for index, phrase in enumerate(invalid, 3):
            await delegate(index, phrase)
            assert not record.event.is_set()

        await delegate(7, answer)
        assert record.event.is_set() and not other.event.is_set()
        if isinstance(record, _ApprovalEntry):
            assert record.result == ('deny' if denial else 'once')
        else:
            assert record.response == 'Green'

        await delegate(8, answer)  # Consumed code cannot settle again or become a fresh request.
        assert not other.event.is_set() and dispatches == [request]

        # A second native card is still live when its matching delegation crosses
        # the wire. Replace the Discord connection while settlement is waiting.
        await post_card(turn, other)
        await wait_for(lambda: len(commentary) == 2)
        _, second_answer = card_answer(1)
        fragment_count = len(bridge.transcripts['input'])
        await utterance(9, second_answer)
        await wait_for(lambda: any(part[2] == second_answer
                                   for part in bridge.transcripts['input'][fragment_count:]))
        generation = adapter.voice_call_generation(7)
        adapter._voice_clients[7]._connection.socket = object()
        assert adapter.voice_call_generation(7) != generation and not bridge.current()
        await asyncio.wait_for(asyncio.shield(bridge.task), 3)
        assert not other.event.is_set() and dispatches == [request]
    finally:
        if not approval:
            clarify_gateway.clear_session(session)
