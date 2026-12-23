"""Private loopback NDJSON against the real chained Discord capture path."""
import asyncio
import base64
import json
import math
import struct
import threading
import wave
from types import SimpleNamespace

import pytest
from nacl.secret import Aead

from plugins.platforms.discord.adapter import DiscordAdapter
from plugins.platforms.discord.voice.receiver import VoiceReceiver


@pytest.fixture
def capture(monkeypatch):
    import discord
    # decode(None) is Opus packet-loss concealment: one 20 ms stereo frame.
    monkeypatch.setattr(discord.opus, 'Decoder', lambda: SimpleNamespace(
        decode=lambda pcm: bytes(3840) if pcm is None else pcm))
    now = [100.0]
    monkeypatch.setattr('plugins.platforms.discord.voice.receiver.time',
                        SimpleNamespace(monotonic=lambda: now[0]))
    notices = []
    channel = SimpleNamespace(id=22, voice_states={42: object(), 43: object()})
    key = b'x' * 32
    vc = SimpleNamespace(channel=channel, _connection=SimpleNamespace(
        ws=object(), secret_key=key, dave_session=None, ssrc=999),
                         is_connected=lambda: True)
    sink = []
    adapter = object.__new__(DiscordAdapter)
    adapter._voice_clients = {7: vc}
    adapter._voice_call_generations = {}
    adapter._voice_moving = set()
    adapter._voice_text_channels = {7: 8}
    async def message(text, **kwargs):
        notices.append((text, kwargs))

    adapter._client = SimpleNamespace(get_guild=lambda _: SimpleNamespace(
        get_member=lambda uid: SimpleNamespace(id=uid, bot=False)),
        get_channel=lambda cid: SimpleNamespace(send=message) if cid == 8 else None)
    adapter._is_allowed_user = lambda uid, **_: uid == '42'
    adapter._voice_input_authorizer = lambda guild, user: (guild, user) == (7, 42)
    adapter._reset_voice_timeout = lambda _: None

    async def deliver(**kwargs):
        sink.append(kwargs)

    adapter._voice_input_callback = deliver
    receiver = VoiceReceiver(vc)
    receiver._running = True
    receiver._resolve_credentials(vc._connection)
    adapter._voice_receivers = {7: receiver}
    seqs = {42: 0, 43: 0}

    def push(frames, uid=42, *, drop=0, map_packet_ssrc=True):
        if map_packet_ssrc:
            receiver.map_ssrc(uid, uid)
        seqs[uid] += drop
        for pcm in frames:
            now[0] += 0.02
            seqs[uid] += 1
            nonce = struct.pack('>I', (uid << 16) | seqs[uid])
            header = struct.pack('>BBHII', 0x80, 0x78, seqs[uid], seqs[uid] * 960, uid)
            ciphertext = Aead(key).encrypt(pcm, header, nonce + b'\0' * 20).ciphertext
            receiver._on_packet(header + ciphertext + nonce)

    return adapter, receiver, now, push, sink, notices


def frames(count, offset=0):
    return [b''.join(struct.pack('<hh', int(24000 * math.sin(i * 0.83)),
                                  int(21000 * math.cos(i * 0.35)))
                     for i in range(start, start + 960))
            for start in range(offset * 960, (offset + count) * 960, 960)]


def test_lost_packet_is_concealed_and_the_phrase_continues(capture):
    _, receiver, _, push, _, _ = capture
    receiver.set_chained_capture(True)
    receiver.update_capture_grants(frozenset({42}))
    push(frames(30))
    push(frames(10, 31), drop=1)
    push(frames(1, 90), drop=-2)  # arrives after a newer packet: dropped, not decoded
    _, _, [frame] = receiver.poll_chained_pcm()
    assert not frame.exact
    assert frame.pcm == b''.join(frames(30)) + bytes(3840) + b''.join(frames(10, 31))


def test_socket_thread_burst_is_kept_while_the_loop_is_busy(capture):
    _, receiver, _, push, _, _ = capture
    receiver.set_chained_capture(True)
    receiver.update_capture_grants(frozenset({42}))
    burst = frames(100)  # 2 s of audio with no event loop draining anything
    worker = threading.Thread(target=push, args=(burst,))
    worker.start()
    worker.join(5)
    _, _, [frame] = receiver.poll_chained_pcm()
    assert frame.exact and frame.pcm == b''.join(burst)


def test_gpt_live_keeps_streaming_past_batch_clip_limit(capture):
    from plugins.platforms.discord.voice.azure_gpt_live.bridge import FoundryInput

    adapter, receiver, _, push, _, _ = capture
    FoundryInput(adapter, 7, receiver, 42, url='', deployment='test')
    receiver.set_chained_capture(True)
    receiver.update_capture_grants(frozenset({42}))
    chunk = frames(50)
    expected = b''.join(chunk)
    for second in range(32):
        push(chunk)
        assert receiver.chained_backlog_bytes(42) == len(expected)
        _, _, [frame] = receiver.poll_chained_pcm()
        assert (frame.offset, frame.pcm) == (second * len(expected), expected)
        assert receiver.chained_backlog_bytes(42) == 0


@pytest.mark.asyncio
async def test_real_receiver_streams_exact_pcm_before_commit(capture, monkeypatch, tmp_path):
    from plugins.platforms.discord.voice import nemotron

    adapter, receiver, now, push, sink, notices = capture
    wire, finished = [], asyncio.Event()
    got_audio = asyncio.Event()

    async def serve(reader, writer):
        try:
            while line := await reader.readline():
                message = json.loads(line)
                wire.append(message)
                if message['op'] == 'start':
                    writer.write(b'{"type":"ready"}\n')
                if message['op'] == 'audio':
                    got_audio.set()
                    writer.write(b'{"type":"partial","text":"do not dispatch"}\n')
                if message['op'] == 'finish':
                    writer.write(b'{"type":"final","text":"Recognized once."}\n')
                await writer.drain()
        finally:
            writer.close()
            finished.set()

    async with await asyncio.start_server(serve, '127.0.0.1', 0) as server:
        monkeypatch.setattr(nemotron, 'PORT', server.sockets[0].getsockname()[1])
        monkeypatch.setattr('speech.transcription.transcriber.transcribe_audio',
                            lambda _: pytest.fail('exact GPU result should win'))
        first, last = frames(35), frames(10, 35)
        second = frames(30, 100)
        # Both pass the adapter allowlist in this scenario; the ordinary gateway policy denies 43.
        adapter._is_allowed_user = lambda *args, **kwargs: True
        async with nemotron.ChainedInput(adapter, 7, receiver) as chained:
            push(first, uid=43)
            push(first)
            async with asyncio.timeout(5):
                await chained.poll()
                await got_audio.wait()
                assert not sink and not any(m['op'] == 'finish' for m in wire)
                now[0] += 1.2  # Same fragment across an ordinary pause.
                await chained.poll()
                assert not sink and not any(m['op'] == 'finish' for m in wire)
                push(last)
                now[0] += 1.4
                await chained.poll()
                quiet_tail = [bytes(3840)]
                push(quiet_tail)
                now[0] += 0.2  # Past the old deadline, not the late packet's deadline.
                await chained.poll()
                assert not sink and not any(m['op'] == 'finish' for m in wire)
                now[0] += 1.31
                await chained.poll()
                await finished.wait()
                await chained.commit
                finished.clear()
                push(second)
                await chained.poll()
                now[0] += 1.51
                await chained.poll()
                await finished.wait()
                await chained.commit
        starts = [i for i, m in enumerate(wire) if m['op'] == 'start']
        assert len(starts) == 2 and starts[0] == 0
        assert wire[starts[0]]['id'] != wire[starts[1]]['id']
        for fragment, clip in zip((wire[:starts[1]], wire[starts[1]:]), (first + last + quiet_tail, second)):
            assert fragment[0]['version'] == 1 and fragment[0]['id']
            assert fragment[-1]['op'] == 'finish'
            assert all(m['op'] == 'audio' for m in fragment[1:-1])
            wav = tmp_path / 'canonical.wav'
            VoiceReceiver.pcm_to_wav(b''.join(clip), str(wav))
            with wave.open(str(wav), 'rb') as canonical:
                assert b''.join(base64.b64decode(m['pcm']) for m in fragment[1:-1]) == canonical.readframes(canonical.getnframes())
        assert [entry['transcript'] for entry in sink] == ['Recognized once.'] * 2
        assert not notices


@pytest.mark.asyncio
@pytest.mark.parametrize('outcome', ['busy', 'empty', 'loss', 'mismatch', 'early-final', 'silence',
                                    'move', 'leave', 'rejoin', 'rekey', 'pause', 'auth-revoked'])
async def test_no_fallback_and_notices_only_for_current_errors(capture, monkeypatch, outcome):
    from plugins.platforms.discord.voice import nemotron

    adapter, receiver, now, push, sink, notices = capture
    got_audio, got_finish, release, closed = (asyncio.Event() for _ in range(4))
    wire = []

    async def serve(reader, writer):
        try:
            while line := await reader.readline():
                op = json.loads(line)['op']
                wire.append(op)
                if op == 'audio' and not got_audio.is_set():
                    got_audio.set()
                    if outcome == 'early-final':
                        writer.write(b'{"type":"final","text":"wrong boundary"}\n')
                if op == 'start' and outcome == 'busy':
                    got_audio.set()
                    writer.write(b'{"type":"error","code":"busy"}\n')
                if op == 'finish':
                    got_finish.set()
                    await release.wait()
                    writer.write(b'{"type":"final","text":""}\n' if outcome in ('empty', 'silence')
                                 else b'{"type":"final","text":"Late final."}\n')
                await writer.drain()
        finally:
            writer.close()
            closed.set()

    async with await asyncio.start_server(serve, '127.0.0.1', 0) as server:
        monkeypatch.setattr(nemotron, 'PORT', server.sockets[0].getsockname()[1])
        monkeypatch.setattr('speech.transcription.transcriber.transcribe_audio',
                            lambda _: pytest.fail('Nemotron mode must not call Whisper'))
        if outcome == 'mismatch':
            monkeypatch.setattr(nemotron, '_canonical_digest', lambda _: b'not the streamed PCM')
        stale = outcome in ('move', 'leave', 'rejoin', 'pause', 'auth-revoked')
        async with nemotron.ChainedInput(adapter, 7, receiver) as chained, asyncio.timeout(6):
            audio = [bytes(3840)] * 35 if outcome == 'silence' else frames(35)
            push(audio)
            await chained.poll()
            await got_audio.wait()
            if outcome == 'loss':
                push(frames(1, 35), drop=1)
            now[0] += 1.51
            await chained.poll()
            if stale:
                await got_finish.wait()
                if outcome == 'move':
                    receiver._vc.channel = SimpleNamespace(id=23, voice_states={42: object()})
                elif outcome == 'leave':
                    adapter._voice_clients.pop(7)
                elif outcome == 'rejoin':
                    adapter._voice_receivers[7] = VoiceReceiver(receiver._vc)
                elif outcome == 'rekey':
                    receiver.refresh_credentials('synthetic rekey')
                elif outcome == 'pause':
                    receiver.pause()
                    receiver.resume()
                else:
                    adapter._voice_input_authorizer = lambda *args: False
            release.set()
            await chained.commit
            await closed.wait()
            if outcome == 'rekey':
                assert [entry['transcript'] for entry in sink] == ['Late final.']
            else:
                assert not sink
            if outcome in ('silence', 'rekey') or stale:
                assert not notices
            else:
                [(text, kwargs)] = notices
                assert 'try again' in text and kwargs['silent'] is True
                assert kwargs['allowed_mentions'].to_dict() == {'parse': []}
                # Another failed fragment in the same call doesn't send another notice.
                push(frames(105))  # >2 seconds at first poll, so no stream can admit this clip
                now[0] += 1.51
                await chained.poll()
                await chained.commit
                assert len(notices) == 1
            if outcome in ('loss', 'busy', 'early-final'):
                assert 'finish' not in wire


def test_nemotron_yaml_reaches_discord_platform_extra(tmp_path, monkeypatch):
    from gateway.config import Platform, load_gateway_config

    monkeypatch.setenv('HERMES_HOME', str(tmp_path))
    (tmp_path / 'config.yaml').write_text('discord:\n  enabled: true\n  nemotron_streaming: true\n')
    cfg = load_gateway_config()
    assert cfg.platforms[Platform.DISCORD].extra['nemotron_streaming'] is True


@pytest.mark.asyncio
@pytest.mark.parametrize('enabled', [False, True])
async def test_actual_listener_uses_batch_only_when_disabled(capture, monkeypatch, enabled):
    from gateway.config import PlatformConfig
    from plugins.platforms.discord.voice import nemotron
    from tests.waiting import async_wait_until

    adapter, receiver, now, push, sink, notices = capture
    adapter.config = PlatformConfig(enabled=True, extra={'nemotron_streaming': enabled})
    batch = []

    def whisper(path):
        batch.append(path)
        return {'success': True, 'transcript': 'Ordinary batch.'}

    async def deny(reader, writer):
        try:
            assert json.loads(await reader.readline())['op'] == 'start'
            writer.write(b'{"type":"error","code":"busy"}\n')
            await writer.drain()
        finally:
            writer.close()

    monkeypatch.setattr('speech.transcription.transcriber.transcribe_audio', whisper)
    async with await asyncio.start_server(deny, '127.0.0.1', 0) as server:
        monkeypatch.setattr(nemotron, 'PORT', server.sockets[0].getsockname()[1])
        listener = asyncio.create_task(adapter._voice_listen_loop(7))
        try:
            if enabled:
                await async_wait_until(lambda: receiver.chained_input, timeout=4)
            push(frames(35))
            now[0] += 1.51
            await async_wait_until(lambda: notices or sink, timeout=4)
            if enabled:
                assert not batch and not sink and len(notices) == 1
            else:
                assert len(batch) == 1 and not notices
                assert [item['transcript'] for item in sink] == ['Ordinary batch.']
        finally:
            listener.cancel()
            await asyncio.gather(listener, return_exceptions=True)
