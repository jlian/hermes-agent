"""Replay Discord voice handshake metadata and encrypted synthetic RTP without Discord I/O."""
import asyncio
import json
import struct
from collections import deque
from types import SimpleNamespace
from unittest.mock import AsyncMock

import aiohttp
import discord
import pytest
from discord.voice_state import ConnectionFlowState, SocketReader, VoiceConnectionState
from nacl.secret import Aead

from gateway.config import PlatformConfig
from plugins.platforms.discord.voice import nemotron
from tests.plugins.test_discord_nemotron_input import capture, frames


@pytest.mark.asyncio
@pytest.mark.parametrize('fenced', [False, True])
async def test_handshake_speaking_survives_start_and_rekey_but_not_reconnect(capture, monkeypatch, fenced):
    adapter, _, _, _, sink, _ = capture
    adapter.config = PlatformConfig(enabled=True, extra={'nemotron_streaming': True})
    for name in ('clients', 'receivers', 'locks', 'sources', 'mixers', 'listen_tasks'):
        setattr(adapter, f'_voice_{name}', {})
    adapter._allowed_user_ids = {'42', '43'}
    adapter._bind_voice_text_channel = lambda *_: None
    adapter._committed_reply_playout_enabled = lambda: fenced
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
        _state = sdk_state

        def _get_voice_client_key(self):
            return 7, 'guild_id'

        def _get_voice_state_pair(self):
            return 7, 22

    assert await adapter.join_voice_channel(Channel(), text_channel_id=8)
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

    async def no_network(self):
        await asyncio.Event().wait()

    monkeypatch.setattr(nemotron.Utterance, '_run', no_network)
    await asyncio.gather(*adapter._voice_listen_tasks.values())
    listener_args = adapter._voice_listen_loop.await_args
    chained = listener_args.kwargs.get('chained') or nemotron.ChainedInput(adapter, 7, receiver)
    try:
        await push(42, frames(30, 50))  # The map alone must not permit decode before a capture grant.
        assert not receiver._decoders
        async with chained:
            await chained.poll()
            await push(43, frames(30))
            await push(44, frames(30))  # The pre-disconnect mapping to authorized user 42 is stale.
            await push(45, frames(30))  # Never mapped.
            await chained.poll()
            assert chained.stream is None and not receiver._decoders

            first = frames(30, 100)
            await push(42, first)
            await chained.poll()
            assert chained.stream is not None, 'handshake SPEAKING was lost before receiver.start()'
            assert chained.stream.queue.get_nowait() == b''.join(first)

            old_ws = conn.ws
            messages.append(describe(key))
            await conn._inner_connect(False, False, False, False)
            assert conn.ws is not old_ws and vc.channel.id == 22
            await conn.hook(conn.ws, {'op': 2, 'd': {'ssrc': 999}})
            await old_ws.received_message(speaking(42))
            await push(42, frames(30, 200))
            await chained.poll()
            assert chained.stream is None and not receiver._decoders

            await conn.ws.received_message(speaking(42))
            first = frames(30, 300)
            await push(42, first)
            await chained.poll()
            assert chained.stream is not None
            stream = chained.stream
            decoder = receiver._decoders[42]
            await conn.ws.received_message(describe(rekey))
            assert receiver._ssrc_to_user[42] == 42
            assert receiver._decoders[42] is decoder
            after_rekey = frames(30, 400)
            await push(42, after_rekey, rekey)
            await chained.poll()
            assert chained.stream is stream
            assert stream.queue.get_nowait() == b''.join(first)
            assert stream.queue.get_nowait() == b''.join(after_rekey)

            # discord.py processes MLS commits without calling the JSON hook.
            # Simulate only the DAVE engine; use the SDK's real binary dispatch.
            dave = SimpleNamespace(epoch=5)
            dave.process_commit = lambda _: setattr(dave, 'epoch', 6)
            conn.dave_session = dave
            await conn.ws.received_message(speaking(42))
            await push(42, frames(30, 500), rekey)
            await chained.poll()
            assert chained.stream is not None
            # Anyone joining or leaving commits a new MLS epoch. SSRCs are unchanged and Discord
            # does not resend SPEAKING, so the caller must stay audible across it.
            stream = chained.stream
            await conn.ws.received_binary_message(struct.pack('>HBH', 1, 29, 0) + b'synthetic')
            assert dave.epoch == 6
            later = frames(30, 600)
            await push(42, later, rekey)
            await chained.poll()
            assert chained.stream is not None, 'MLS epoch change made the caller inaudible'
            heard = b''
            for queue in {id(stream.queue): stream.queue, id(chained.stream.queue): chained.stream.queue}.values():
                while not queue.empty():
                    heard += queue.get_nowait()
            assert heard.endswith(b''.join(later))
            assert not sink
    finally:
        receiver.stop()
