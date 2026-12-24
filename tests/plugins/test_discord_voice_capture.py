"""The shared receiver and GPT-Live's call capture grants, over encrypted synthetic RTP."""
import asyncio
import json
import math
import struct
import threading
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import discord
import pytest
from discord.voice_state import ConnectionFlowState, SocketReader, VoiceConnectionState
from nacl.secret import Aead

from gateway.config import PlatformConfig
from plugins.platforms.discord.adapter import DiscordAdapter
from plugins.platforms.discord.voice import azure_gpt_live
from plugins.platforms.discord.voice.azure_gpt_live import FoundryInput
from plugins.platforms.discord.voice.fenced_playout import FencedVoiceClient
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
    adapter, receiver, _, push, _, _ = capture
    FoundryInput(adapter, 7, receiver, 42, url='', deployment='test')
    receiver.set_chained_capture(True)
    receiver.update_capture_grants(frozenset({42}))
    push(frames(30))
    push(frames(10, 31), drop=1)
    push(frames(1, 90), drop=-2)  # arrives after a newer packet: dropped, not decoded
    _, _, [frame] = receiver.poll_chained_pcm()
    assert frame.pcm == b''.join(frames(30)) + bytes(3840) + b''.join(frames(10, 31))


def test_socket_thread_burst_is_kept_while_the_loop_is_busy(capture):
    adapter, receiver, _, push, _, _ = capture
    FoundryInput(adapter, 7, receiver, 42, url='', deployment='test')
    receiver.set_chained_capture(True)
    receiver.update_capture_grants(frozenset({42}))
    burst = frames(100)  # 2 s of audio with no event loop draining anything
    worker = threading.Thread(target=push, args=(burst,))
    worker.start()
    worker.join(5)
    _, _, [frame] = receiver.poll_chained_pcm()
    assert frame.pcm == b''.join(burst)


def test_gpt_live_keeps_streaming_past_batch_clip_limit(capture):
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


def bridge_for(adapter, receiver, allowed=lambda: True):
    """A GPT-Live call input whose runtime grant is ``allowed`` (``begin()`` binds the real one)."""
    bridge = FoundryInput(adapter, 7, receiver, 42, url='', deployment='test')
    bridge.current = allowed
    bridge.enable_capture()
    return bridge


def collect(bridge) -> bytes:
    """One mic tick: publish grants, then keep only PCM the call may still send."""
    bridge._refresh_grants()
    epoch, pause, polled = bridge.receiver.poll_chained_pcm()
    return b''.join(frame.pcm or b'' for frame in polled
                    if bridge._current((bridge.capture_generation, epoch, pause), frame))


def test_pregrant_pcm_is_never_collected(capture):
    adapter, receiver, _, push, _, _ = capture
    granted = [False]
    bridge = bridge_for(adapter, receiver, lambda: granted[0])
    denied_prefix = b''.join(frames(20))
    push([denied_prefix[i:i + 3840] for i in range(0, len(denied_prefix), 3840)])
    assert not collect(bridge)
    granted[0] = True
    collect(bridge)  # a grant reaches the receiver on the next capture tick
    push(frames(15, 20))
    heard = collect(bridge)
    assert heard == b''.join(frames(15, 20))


def test_revocation_drops_buffered_pcm_and_resets_decoder(capture):
    adapter, receiver, _, push, _, _ = capture
    granted = [True]
    bridge = bridge_for(adapter, receiver, lambda: granted[0])
    push(frames(30))
    assert 42 in receiver._decoders
    granted[0] = False
    assert not collect(bridge), 'revoked PCM was collected'
    assert 42 not in receiver._decoders, 'revoked decoder remains'
    granted[0] = True
    collect(bridge)
    push(frames(30, 100))
    assert collect(bridge) == b''.join(frames(30, 100))


def test_unmapped_sole_speaker_pcm_never_becomes_eligible(capture, monkeypatch):
    adapter, receiver, _, push, _, _ = capture
    receiver._vc.user = SimpleNamespace(id=999)
    receiver._vc.channel.members = [SimpleNamespace(id=42, bot=False)]
    receiver._vc.channel.voice_states.pop(43)
    real_map = receiver.map_ssrc
    monkeypatch.setattr(receiver, 'map_ssrc', lambda *_: None)
    bridge = bridge_for(adapter, receiver)
    inferred = frames(20)
    push(inferred)
    real_map(42, 42)
    push(frames(15, 20))
    assert b''.join(inferred) not in collect(bridge), 'inferred pre-SPEAKING audio was collected'


def test_udp_worker_does_not_reauthorize_or_restamp_waiting_ciphertext(capture):
    adapter, receiver, _, push, _, _ = capture
    owner = threading.get_ident()
    granted = [False]
    thread_ids = []

    def allowed():
        thread_ids.append(threading.get_ident())
        return granted[0]

    bridge = bridge_for(adapter, receiver, allowed)

    def worker_push(pcm):
        # Join without yielding: the event loop cannot see queued callbacks before the grant.
        worker = threading.Thread(target=push, args=(pcm,))
        worker.start()
        worker.join(1)
        assert not worker.is_alive()

    worker_push(frames(30))
    granted[0] = True
    assert not collect(bridge)
    assert not collect(bridge) and 42 not in receiver._decoders

    worker_push(frames(30, 100))
    granted[0] = False
    collect(bridge)
    granted[0] = True
    assert not collect(bridge)
    assert not collect(bridge) and 42 not in receiver._decoders

    fresh = frames(30, 200)
    worker_push(fresh)
    assert collect(bridge) == b''.join(fresh)
    assert set(thread_ids) == {owner}


@pytest.mark.asyncio
async def test_handshake_speaking_survives_start_and_rekey_but_not_reconnect(capture, monkeypatch):
    adapter, _, _, _, sink, _ = capture
    adapter.config = PlatformConfig(enabled=True, extra={'azure_gpt_live': {
        'enabled': True, 'endpoint': 'https://synthetic.openai.azure.com', 'deployment': 'test-live'}})
    monkeypatch.setattr(azure_gpt_live, 'load_key', lambda: 'test-key')
    monkeypatch.setattr(FoundryInput, 'begin', AsyncMock())  # No provider socket; capture only.
    for name in ('clients', 'receivers', 'locks', 'sources', 'mixers', 'listen_tasks', 'timeout_tasks'):
        setattr(adapter, f'_voice_{name}', {})
    adapter._allowed_user_ids = {'42', '43'}
    adapter._bind_voice_text_channel = lambda *_: None
    adapter._install_voice_mixer = AsyncMock()
    adapter._voice_listen_loop = AsyncMock()
    adapter._is_allowed_user = lambda *a, **kw: True  # The capture policy still denies user 43.
    sdk_clients = {}
    sdk_state = SimpleNamespace(loop=asyncio.get_running_loop(), user=SimpleNamespace(id=999),
                                _get_voice_client=sdk_clients.get, _add_voice_client=sdk_clients.__setitem__)
    sdk_client = SimpleNamespace(_connection=sdk_state)
    sdk_state._get_client = lambda: sdk_client
    key, rekey = b'a' * 32, b'b' * 32

    def speaking(uid, ssrc=None):
        return {'op': 5, 'd': {'ssrc': ssrc or uid, 'user_id': str(uid), 'speaking': 1}}

    def describe(secret):
        return {'op': 4, 'd': {'mode': 'aead_xchacha20_poly1305_rtpsize',
                               'secret_key': list(secret), 'dave_protocol_version': 0}}

    messages = deque([speaking(42, 44), {'op': 13, 'd': {'user_id': '42'}},
                      speaking(42), speaking(43), describe(key)])

    async def receive(**_):
        return SimpleNamespace(type=aiohttp.WSMsgType.TEXT, data=json.dumps(messages.popleft()))

    async def websocket(*_, **__):
        return SimpleNamespace(receive=receive, send_str=AsyncMock())

    sdk_state.http = SimpleNamespace(ws_connect=websocket)

    async def voice_transport_ready(conn, **_):
        conn.state = ConnectionFlowState.got_both_voice_updates
        conn.endpoint, conn.server_id, conn.session_id, conn.ssrc = 'offline', 7, 'replay', 999
        conn.ip, conn.socket = '127.0.0.1', object()

    monkeypatch.setattr(VoiceConnectionState, '_voice_connect', voice_transport_ready)
    monkeypatch.setattr(VoiceConnectionState, '_poll_voice_ws', AsyncMock())
    monkeypatch.setattr(SocketReader, 'start', lambda _: None)  # No UDP reads outside the replay.

    class Channel(discord.abc.Connectable):
        id = 22
        guild = SimpleNamespace(id=7)
        voice_states = {42: object(), 43: object()}
        members = [SimpleNamespace(id=42, bot=False)]
        _state = sdk_state

        def _get_voice_client_key(self):
            return 7, 'guild_id'

        def _get_voice_state_pair(self):
            return 7, 22

    assert await adapter.join_voice_channel(Channel(), text_channel_id=8, source={'user_id': '42'},
                                            azure_gpt_live=True)
    receiver = adapter._voice_receivers[7]
    vc = sdk_clients[7]
    conn = vc._connection
    seq = 0

    async def push(uid, pcm, secret=key):
        def from_udp_worker():
            nonlocal seq
            for sample in pcm:
                seq += 1
                hdr = struct.pack('>BBHII', 0x80, 0x78, seq, seq * 960, uid)
                nonce = struct.pack('>I', seq)
                packet = hdr + Aead(secret).encrypt(sample, hdr, nonce + b'\0' * 20).ciphertext + nonce
                for callback in conn._socket_reader._callbacks:
                    callback(packet)
        await asyncio.to_thread(from_udp_worker)

    await asyncio.gather(*adapter._voice_listen_tasks.values())
    bridge = adapter._voice_listen_loop.await_args.kwargs['chained']
    assert isinstance(bridge, FoundryInput) and bridge.receiver is receiver
    assert isinstance(vc, FencedVoiceClient)
    bridge.current = lambda: True  # what begin() binds for the connected owner
    try:
        await push(42, frames(30, 50))  # The map alone must not permit decode before a capture grant.
        assert not receiver._decoders
        collect(bridge)
        await push(43, frames(30))
        await push(44, frames(30))  # The pre-disconnect mapping to authorized user 42 is stale.
        await push(45, frames(30))  # Never mapped.
        assert not collect(bridge) and not receiver._decoders

        first = frames(30, 100)
        await push(42, first)
        assert collect(bridge) == b''.join(first), 'handshake SPEAKING was lost before receiver.start()'

        old_ws = conn.ws
        messages.append(describe(key))
        await conn._inner_connect(False, False, False, False)
        assert conn.ws is not old_ws and vc.channel.id == 22
        await conn.hook(conn.ws, {'op': 2, 'd': {'ssrc': 999}})
        await old_ws.received_message(speaking(42))
        await push(42, frames(30, 200))
        assert not collect(bridge) and not receiver._decoders

        await conn.ws.received_message(speaking(42))
        first = frames(30, 300)
        await push(42, first)
        assert collect(bridge) == b''.join(first)
        decoder = receiver._decoders[42]
        await conn.ws.received_message(describe(rekey))
        assert receiver._ssrc_to_user[42] == 42
        assert receiver._decoders[42] is decoder
        after_rekey = frames(30, 400)
        await push(42, after_rekey, rekey)
        assert collect(bridge) == b''.join(after_rekey)

        # discord.py processes MLS commits without calling the JSON hook.
        # Simulate only the DAVE engine; use the SDK's real binary dispatch.
        dave = SimpleNamespace(epoch=5)
        dave.process_commit = lambda _: setattr(dave, 'epoch', 6)
        conn.dave_session = dave
        await conn.ws.received_message(speaking(42))
        await push(42, frames(30, 500), rekey)
        assert collect(bridge)
        # Anyone joining or leaving commits a new MLS epoch. SSRCs are unchanged and Discord
        # does not resend SPEAKING, so the caller must stay audible across it.
        await conn.ws.received_binary_message(struct.pack('>HBH', 1, 29, 0) + b'synthetic')
        assert dave.epoch == 6
        later = frames(30, 600)
        await push(42, later, rekey)
        assert collect(bridge).endswith(b''.join(later)), 'MLS epoch change made the caller inaudible'
        assert not sink
    finally:
        receiver.stop()
