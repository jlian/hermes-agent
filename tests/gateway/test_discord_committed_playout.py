"""Committed Discord reply → configured speech provider → real mixer → simulated peer."""
import asyncio
import io
import json
import os
import struct
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SendResult, SessionSource
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run_voice import GatewayVoiceMixin
from hermes_constants import get_hermes_home
from plugins.platforms.discord.adapter import DiscordAdapter, _voice_mixer_module
from plugins.platforms.discord.voice.receiver import VoiceReceiver
from tests.waiting import async_wait_until

pytest.importorskip("numpy")
discord = pytest.importorskip("discord")
from discord.player import AudioPlayer
from discord.voice_state import VoiceConnectionState

HEAD = "The first sentence is ready."
TAIL = "The rest of the answer is still being synthesized."
FINAL = f"{HEAD} {TAIL}"


@pytest.fixture
def speech_server(monkeypatch):
    state = SimpleNamespace(requests=[], release=threading.Event(), finished={}, fail=None, delays={})

    class Speech(BaseHTTPRequestHandler):
        def do_POST(self):
            assert self.path == "/v1/audio/speech"
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = request["input"]
            state.requests.append((text, request["response_format"]))
            if text == TAIL:
                state.release.wait(5)
            if text in state.delays:
                threading.Event().wait(state.delays[text])
            if text == state.fail:
                self.send_error(400)
                return
            sample, frames = {HEAD: (1000, 25), TAIL: (2000, 25), FINAL: (1000, 50)}[text]
            audio = io.BytesIO()
            with wave.open(audio, "wb") as wav:
                wav.setparams((2, 2, 48000, 0, "NONE", "not compressed"))
                wav.writeframes(struct.pack("<h", sample) * frames * 1920)
            payload = audio.getvalue()
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            state.finished[text] = time.monotonic()

        def log_message(self, *_args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Speech) as server:
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        monkeypatch.setenv("OPENAI_API_KEY", "synthetic-loopback-only")
        state.config = get_hermes_home() / "config.yaml"
        state.config.write_text(
            f"tts:\n  provider: openai\n  openai:\n    base_url: http://127.0.0.1:{server.server_port}/v1\n"
            "    model: synthetic-tts\n    voice: synthetic\n"
        )
        try:
            yield state
        finally:
            state.release.set()
            server.shutdown()
            worker.join()


class SimulatedPeer:
    def __init__(self, adapter, guild_id):
        self.channel = SimpleNamespace(id=900)
        self.source = _voice_mixer_module().VoiceMixer()
        self.audible = asyncio.Event()
        self.frames = []
        self.timer = None
        self.after = None
        self.receiver = VoiceReceiver(self)
        adapter._voice_clients[guild_id] = self
        adapter._voice_mixers[guild_id] = self.source
        adapter._voice_receivers[guild_id] = self.receiver
        self.loop = asyncio.get_running_loop()

    def is_connected(self):
        return True

    def is_playing(self):
        return self.source is not None

    def play(self, source, *, after):
        assert self.source is None
        self.source, self.after = source, after

    def finish_clip(self):
        source, after = self.source, self.after
        self.source = self.after = None
        if source is not None:
            source.cleanup()
        if after is not None:
            after(None)

    def tick(self):
        pcm = self.source.read() if self.source else None
        if pcm and getattr(pcm, "on_send", None) is not None:
            pcm.on_send()  # simulated peer accepts this frame immediately
        if pcm == b"":
            self.finish_clip()
        elif pcm and pcm != _voice_mixer_module().SILENCE_FRAME:
            self.frames.append((time.monotonic(), struct.unpack_from("<h", pcm)[0], self.receiver._pause_depth))
            self.audible.set()
        self.timer = self.loop.call_later(0.020, self.tick)

    def stop(self):
        if self.timer:
            self.timer.cancel()


@pytest.fixture
def setup():
    def make(enabled=True, bound=True, *, runtime_config=False):
        adapter = DiscordAdapter(PlatformConfig(enabled=True, token="synthetic"))
        if not runtime_config:
            adapter._voice_fx_cfg.update(committed_reply_playout=enabled, lead_silence_ms=0)
        adapter._auto_tts_enabled_chats.add("700")
        adapter._voice_text_channels[1] = 700
        adapter._reset_voice_timeout = lambda _: None
        adapter._start_typing_refresh = lambda *a: None
        adapter._send_final_text = AsyncMock()
        adapter.emit_warning = AsyncMock(return_value=SendResult(success=True))
        adapter._message_handler = AsyncMock(return_value=FINAL)
        peer = SimulatedPeer(adapter, 1)
        event = MessageEvent(text="Original utterance", message_type=MessageType.VOICE,
                             source=SessionSource(platform=Platform.DISCORD, chat_id="700", guild_id="1"))
        if bound:
            event._voice_call_generation = adapter.voice_call_generation(1)
        return adapter, peer, event

    return make


@pytest.mark.asyncio
async def test_first_committed_sentence_reaches_mixer_before_tail_finishes(setup, speech_server):
    config = speech_server.config
    config.write_text(config.read_text() + "discord:\n  voice_fx:\n    committed_reply_playout: true\n    lead_silence_ms: 0\n")
    adapter, peer, event = setup(runtime_config=True)
    committed = asyncio.Event()

    async def handler(_):
        await committed.wait()
        return FINAL

    adapter._message_handler = handler
    peer.tick()
    turn = asyncio.create_task(adapter._process_message_in_task(event, "test"))
    try:
        # No TTS, not even a request, while the handler has no committed reply.
        await asyncio.sleep(0)
        assert not speech_server.requests
        committed.set()
        await asyncio.wait_for(peer.audible.wait(), 8)
        assert speech_server.requests[0] == (HEAD, "wav")
        await async_wait_until(lambda: (TAIL, "wav") in speech_server.requests)
        assert TAIL not in speech_server.finished
        speech_server.release.set()
        await asyncio.wait_for(turn, 8)
        assert speech_server.requests == [(HEAD, "wav"), (TAIL, "wav")]
        assert len(peer.frames) == 50
        assert [sample for _, sample, _ in peer.frames][24:26] == [1000, 2000]
        assert all(pause > 0 for _, _, pause in peer.frames)
        assert peer.receiver._pause_depth == 0
        assert adapter._send_final_text.await_args.args[2] == FINAL
    finally:
        speech_server.release.set()
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        peer.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [HEAD, TAIL])
async def test_whole_reply_fallback_only_before_audible_speech(setup, speech_server, failure):
    adapter, peer, event = setup()
    speech_server.fail = failure
    speech_server.release.set()  # The tail may fail while most of the head is still queued.
    peer.tick()
    try:
        await asyncio.wait_for(adapter._process_message_in_task(event, "test"), 8)
    finally:
        peer.stop()
    if failure == HEAD:
        assert speech_server.requests == [(HEAD, "wav"), (FINAL, "mp3")]
        assert len(peer.frames) == 50
        adapter.emit_warning.assert_not_awaited()
    else:
        assert speech_server.requests == [(HEAD, "wav"), (TAIL, "wav")]
        assert len(peer.frames) == 25
        assert peer.frames[-1][1] == 1000
        adapter.emit_warning.assert_awaited_once()
    assert all(pause > 0 for _, _, pause in peer.frames)
    assert peer.receiver._pause_depth == 0
    assert adapter._send_final_text.await_args.args[2] == FINAL


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["text-rebind", "external-move", "external-move-event"])
async def test_binding_change_drops_queued_frames_without_waiting_for_turn_poll(setup, speech_server, change):
    adapter, peer, event = setup()
    vm = _voice_mixer_module()
    peer.tick()
    turn = asyncio.create_task(adapter._process_message_in_task(event, "test"))
    try:
        await asyncio.wait_for(peer.audible.wait(), 8)
        peer.stop()  # Manually read the next frame at the rebind edge, without yielding to a poll.
        if change == "text-rebind":
            adapter._bind_voice_text_channel(1, 800, None)
        elif change == "external-move":
            peer.channel = SimpleNamespace(id=901)  # discord.py updates transport before the bot's event callback.
        else:
            adapter._on_own_voice_channel_changed(1, SimpleNamespace(id=901))
        assert peer.source.read() == vm.SILENCE_FRAME
        assert peer.source.play_speech(struct.pack("<h", 3000) * 1920 * 4) is not None
        await asyncio.wait_for(turn, 8)
        assert peer.source.read() != vm.SILENCE_FRAME
        assert not any(text == FINAL for text, _ in speech_server.requests)
        assert adapter._send_final_text.await_args.args[2] == FINAL
    finally:
        speech_server.release.set()
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        peer.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("edge", ["mute", "replace-turn", "mute-after-read", "mute-unmute-after-read",
                                  "replace-after-read", "reconnect", "same-channel-reconnect", "normal"])
async def test_actual_player_never_sends_invalidated_committed_pcm(setup, edge):
    adapter, peer, event = setup()
    vm = _voice_mixer_module()
    loop = asyncio.get_running_loop()
    tail_entered, tail_release = asyncio.Event(), asyncio.Event()
    requests, packets = [], []
    # Use the installed SDK player *and* VoiceClient's encode/RTP/encryption/write
    # routine; only its Discord endpoints are simulated. The socket is the oracle.
    cls = getattr(getattr(vm, "fenced_playout", None), "FencedVoiceClient", discord.VoiceClient)
    vc = object.__new__(cls)
    vc.loop = loop
    vc.channel = peer.channel
    vc.sequence = vc.timestamp = vc._incr_nonce = 0
    if not discord.opus.is_loaded():
        try:
            discord.opus.load_opus("libopus.so.0")
        except OSError:
            pytest.skip("SDK packet regression requires native libopus")
    vc.encoder = discord.opus.Encoder()

    def socket_for(channel_id):
        return SimpleNamespace(sendall=lambda data: packets.append((channel_id, data, peer.receiver._pause_depth)))

    vc._connection = SimpleNamespace(ws=object(), socket=socket_for(900), timeout=1,
                                     dave_session=None, ssrc=123, secret_key=bytes(32),
                                     mode="aead_xchacha20_poly1305_rtpsize", is_connected=lambda: True)
    vc._connection.send_packet = lambda packet: VoiceConnectionState.send_packet(vc._connection, packet)
    adapter._voice_clients[1] = vc
    player = AudioPlayer(peer.source, vc)
    vc._player = player
    vc.is_playing = lambda: True  # this harness single-steps a continuous mixer
    player._speak = lambda _: None
    player.send_silence = lambda: None
    event._voice_call_generation = adapter.voice_call_generation(1)

    async def synth(text, *_):
        requests.append(text)
        if text == TAIL:
            tail_entered.set()
            await tail_release.wait()
        return struct.pack("<h", 2000) * (vm.FRAME_SIZE // 2) * 10

    def invalidate():
        if edge.startswith("mute"):
            GatewayVoiceMixin()._set_adapter_auto_tts_disabled(adapter, "700", disabled=True)
            assert not adapter._should_auto_tts_for_chat("700")
            if edge == "mute-unmute-after-read":
                GatewayVoiceMixin()._set_adapter_auto_tts_enabled(adapter, "700", enabled=True)
        elif edge.startswith("replace"):
            adapter._active_sessions["test"].set()
        elif edge.endswith("reconnect"):
            if edge == "reconnect":
                vc.channel = SimpleNamespace(id=901)
            vc._connection.ws = object()
            vc._connection.socket = socket_for(vc.channel.id)
            # No adapter event or turn poll required for the send fence.

    adapter._synthesize_committed_pcm = synth
    turn = asyncio.create_task(adapter._process_message_in_task(event, "test"))
    try:
        await asyncio.wait_for(tail_entered.wait(), 2)
        assert requests == [HEAD, TAIL] and peer.receiver._pause_depth == 1
        if edge in ("mute", "replace-turn"):
            invalidate()
            assert peer.source.read() == vm.SILENCE_FRAME
        else:
            sender_checks, transitions = 0, 0
            # The player checks connected immediately after source.read(); avoid
            # conflating that check with the transport check inside the mixer.
            sender_thread = None
            read_finished = False
            reconnected = False
            read = player.source.read

            def read_then_mark():
                nonlocal read_finished
                frame = read()
                read_finished = True
                return frame

            async def transition():
                nonlocal transitions
                transitions += 1
                invalidate()

            def connected():
                nonlocal sender_checks
                if threading.current_thread() is sender_thread and read_finished and not reconnected:
                    sender_checks += 1
                    if sender_checks == 1 and edge != "normal":
                        if edge.endswith("reconnect"):
                            return False
                        asyncio.run_coroutine_threadsafe(transition(), loop).result(2)
                return True

            def wait_until_connected(_):
                nonlocal reconnected
                asyncio.run_coroutine_threadsafe(transition(), loop).result(2)
                reconnected = True
                return True

            def run_one_frame():
                nonlocal sender_thread
                sender_thread = threading.current_thread()
                send_packet = vc.send_audio_packet

                def send(data, *, encode):
                    try:
                        send_packet(data, encode=encode)
                    finally:
                        player._end.set()

                vc.send_audio_packet = send
                try:
                    player._do_run()
                finally:
                    vc._connection.is_connected = lambda: True
                    player.source.read = read

            # The run loop's final connection check follows _end.set().
            vc._connection.is_connected = lambda: True if player._end.is_set() else connected()
            vc._connection.wait = wait_until_connected
            player.source.read = read_then_mark
            await asyncio.wait_for(asyncio.to_thread(run_one_frame), 2)
            assert transitions == (0 if edge == "normal" else 1)
            assert bool(packets) == (edge == "normal"), edge
            if packets:
                assert packets[0][0] == 900 and packets[0][2] == 1
        if edge == "normal":
            peer.tick()
            tail_release.set()
        await asyncio.wait_for(turn, 2)
        assert peer.receiver._pause_depth == 0
        assert peer.source.read() == vm.SILENCE_FRAME
    finally:
        tail_release.set()
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        peer.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [False, True])
async def test_join_selects_fenced_client_only_when_opted_in(setup, enabled, monkeypatch):
    adapter, peer, _ = setup(enabled=enabled)
    adapter._client = object()
    adapter._voice_clients.clear()
    adapter._voice_live_calls = None
    adapter._voice_listen_loop = AsyncMock()
    adapter._install_voice_mixer = AsyncMock()
    monkeypatch.setattr(VoiceReceiver, "start", lambda self: None)
    connect = AsyncMock(return_value=peer)
    channel = SimpleNamespace(id=900, guild=SimpleNamespace(id=1), connect=connect)
    try:
        assert await adapter.join_voice_channel(channel, text_channel_id=700)
        if enabled:
            cls = connect.await_args.kwargs["cls"]
            assert issubclass(cls, discord.VoiceClient) and cls is not discord.VoiceClient
        else:
            connect.assert_awaited_once_with()
    finally:
        await asyncio.gather(*adapter._voice_listen_tasks.values())


@pytest.mark.asyncio
async def test_buffered_speech_cannot_enter_during_gap_in_committed_stream(setup, speech_server):
    adapter, peer, event = setup()
    peer.tick()
    turn = asyncio.create_task(adapter._process_message_in_task(event, "test"))
    try:
        await asyncio.wait_for(peer.audible.wait(), 8)
        await async_wait_until(lambda: not peer.source.speech_active)
        assert peer.receiver._pause_depth == 1
        blocked = peer.source.play_speech(b"\x01\x01" * 1920)
        assert blocked is None
        adapter._voice_fx_cfg["enabled"] = True  # Also exercise a real late ack using the configured provider.
        assert not await adapter.play_ack_in_voice(1, HEAD)
        assert not peer.source.speech_active
        speech_server.release.set()
        await asyncio.wait_for(turn, 8)
        assert len(peer.frames) == 50
    finally:
        speech_server.release.set()
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        peer.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("bound,flag", [(True, False), (False, True)])
async def test_disabled_or_unbound_reply_uses_stock_buffered_tts(setup, speech_server, bound, flag):
    adapter, peer, event = setup(enabled=flag, bound=bound, runtime_config=not flag)
    peer.tick()
    try:
        await asyncio.wait_for(adapter._process_message_in_task(event, "test"), 8)
    finally:
        peer.stop()
    assert speech_server.requests == [(FINAL, "mp3")]
    assert len(peer.frames) == 50
    assert adapter._send_final_text.await_args.args[2] == FINAL


@pytest.mark.asyncio
async def test_no_mixer_retains_whole_reply_on_the_one_shot_player(setup, speech_server):
    adapter, peer, event = setup()
    peer.finish_clip()
    adapter._voice_mixers.clear()
    peer.tick()
    try:
        await asyncio.wait_for(adapter._process_message_in_task(event, "test"), 8)
    finally:
        peer.stop()
        peer.finish_clip()
    assert speech_server.requests == [(FINAL, "mp3")]
    assert len(peer.frames) == 50
    assert all(pause > 0 for _, _, pause in peer.frames)
    assert adapter._send_final_text.await_args.args[2] == FINAL


@pytest.mark.asyncio
async def test_already_delivered_text_uses_the_same_committed_voice_path(setup, speech_server):
    adapter, peer, event = setup()
    runner = GatewayVoiceMixin()
    runner._delivery_adapter_for = lambda _: adapter
    runner._reply_will_be_spoken = lambda *_: True
    peer.tick()
    turn = asyncio.create_task(runner._send_voice_reply(event, FINAL))
    try:
        await asyncio.wait_for(peer.audible.wait(), 8)
        assert speech_server.requests[0] == (HEAD, "wav")
        assert TAIL not in speech_server.finished
        speech_server.release.set()
        await asyncio.wait_for(turn, 8)
    finally:
        speech_server.release.set()
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        peer.stop()
    assert len(peer.frames) == 50
    assert speech_server.requests == [(HEAD, "wav"), (TAIL, "wav")]


@pytest.mark.asyncio
async def test_measure_playout_on_paced_peer(setup, speech_server):
    artifacts = os.getenv("HERMES_E2E_ARTIFACTS")
    if not artifacts:
        pytest.skip("opt-in pacing measurement; set HERMES_E2E_ARTIFACTS to an isolated directory")
    speech_server.release.set()
    speech_server.delays = {HEAD: 0.30, TAIL: 1.05, FINAL: 1.35}

    async def observe(enabled):
        adapter, peer, event = setup(enabled=enabled)
        onset = time.monotonic()

        async def handler(_):
            nonlocal onset
            onset = time.monotonic()  # commit boundary of the simulated turn
            return FINAL

        adapter._message_handler = handler
        peer.tick()
        try:
            await asyncio.wait_for(adapter._process_message_in_task(event, "test"), 10)
            total = time.monotonic() - onset
        finally:
            peer.stop()
        assert len(peer.frames) == 50
        assert adapter._send_final_text.await_args.args[2] == FINAL
        return {"first_pcm_s": peer.frames[0][0] - onset, "last_pcm_s": peer.frames[-1][0] - onset,
                "complete_s": total, "final_wav_ready_s": speech_server.finished[TAIL if enabled else FINAL] - onset}

    await observe(False)  # Warm provider and decode imports before taking samples.
    trials = {"buffered": [], "committed": []}
    for enabled in (False, True, True, False, False, True):
        trials["committed" if enabled else "buffered"].append(await observe(enabled))
    medians = {mode: {key: median(trial[key] for trial in rows) for key in rows[0]}
               for mode, rows in trials.items()}
    (Path(artifacts) / "discord-committed-playout-timing.json").write_text(json.dumps(
        {"synthetic_service_seconds": speech_server.delays, "trials": trials, "medians": medians}, indent=2) + "\n")
