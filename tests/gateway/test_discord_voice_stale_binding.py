"""An utterance is dispatched only into the conversation it was captured for.

``_process_voice_input`` awaits WAV conversion and STT, then the gateway callback reads the guild's
binding as it is at that moment. A ``/voice join`` from another text channel during transcription
rewrote the binding, and the old utterance became a turn in the new conversation, with its prompt,
skills and replies. The listen loop transcribes a poll batch serially, so a later utterance of the
same batch must keep the binding of the batch, not one set during an earlier utterance's STT.
Speech the receiver still buffers when the binding moves or the call closes is dropped too.
A programmatic ``join_voice_channel`` while
already connected applies the requested binding the same way, rather than keeping the old one.
"""
from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms.base import SessionSource
from gateway.platforms.event import MessageEvent, MessageType
from gateway.run_voice import GatewayVoiceMixin
from plugins.platforms.discord.adapter import DiscordAdapter
from plugins.platforms.discord.voice.receiver import VoiceReceiver

_GUILD, _USER = 1, 42


class _OneBatchReceiver:
    """One check_silence() batch of two utterances, both completed while bound to channel 700."""

    def __init__(self) -> None:
        self._running = True

    def check_silence(self) -> list[tuple[int, bytes]]:
        self._running = False
        return [(_USER, b"\x00" * 9600), (_USER + 1, b"\x00" * 9600)]

    def stop(self) -> None:
        self._running = False


@pytest.mark.asyncio
@pytest.mark.parametrize("bound_after,dispatched", [
    (700, 2),    # unchanged binding, still the same call
    (800, 0),    # /voice join from another text channel during the first utterance's STT
])
async def test_transcribed_utterance_keeps_its_captured_binding(bound_after: int, dispatched: int) -> None:
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    adapter._voice_text_channels = {_GUILD: 700}
    adapter._voice_clients[_GUILD] = _ConnectedVoiceClient(900)
    adapter._voice_receivers[_GUILD] = cast(VoiceReceiver, _OneBatchReceiver())
    adapter._voice_input_callback = callback = AsyncMock()
    adapter._is_allowed_user = MagicMock(return_value=True)
    adapter._reset_voice_timeout = MagicMock()
    started, release = threading.Event(), threading.Event()

    def transcribe(_path: str) -> dict[str, object]:
        started.set()
        release.wait(5)
        return {"success": True, "transcript": "what broke on the ingest box"}

    with patch("plugins.platforms.discord.voice.receiver.VoiceReceiver.pcm_to_wav"), \
         patch("speech.transcription.transcriber.transcribe_audio", side_effect=transcribe):
        task = asyncio.ensure_future(adapter._voice_listen_loop(_GUILD))
        while not started.is_set():
            await asyncio.sleep(0.01)
        adapter._voice_text_channels[_GUILD] = bound_after
        release.set()
        await task

    assert callback.await_count == dispatched


_SSRC, _BYTES_PER_SECOND = 7, 48000 * 2 * 2


def _speak(receiver: VoiceReceiver, seconds: float) -> None:
    """Decoded PCM arriving for one speaker, as the packet hook appends it."""
    with receiver._lock:
        receiver._buffers[_SSRC].extend(b"\x01\x00" * int(seconds * _BYTES_PER_SECOND / 2))
        receiver._last_packet_time[_SSRC] = time.monotonic()


def _fall_silent(receiver: VoiceReceiver) -> None:
    receiver._last_packet_time[_SSRC] = time.monotonic() - 2 * receiver.SILENCE_THRESHOLD


async def _voice_join_from(adapter: DiscordAdapter, chat_id: str, tmp_path: Path) -> None:
    """``/voice join`` through the gateway handler while the bot is already in the voice channel."""
    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner.adapters, runner._voice_mode = {}, {}
    runner._VOICE_MODE_PATH = tmp_path / "gateway_voice_mode.json"
    runner._session_db, runner.session_store = None, MagicMock()
    runner._is_user_authorized = MagicMock(return_value=True)
    platform = MagicMock()
    platform.value = "discord"
    source = SessionSource(chat_id=chat_id, user_id="owner", platform=platform)
    source.thread_id = None
    event = MessageEvent(text="/voice join", message_type=MessageType.TEXT, source=source)
    event.raw_message = SimpleNamespace(guild_id=_GUILD, guild=None)
    runner.adapters[platform] = adapter
    channel = SimpleNamespace(id=900, guild=SimpleNamespace(id=_GUILD), name="General")
    adapter._client = SimpleNamespace(get_guild=lambda _: None)
    adapter.get_user_voice_channel = AsyncMock(return_value=channel)
    with patch("plugins.platforms.discord.adapter.DISCORD_AVAILABLE", True):
        await runner._handle_voice_channel_join(event)


def _listening_adapter() -> tuple[DiscordAdapter, VoiceReceiver]:
    adapter = DiscordAdapter(PlatformConfig(enabled=True, token="fake"))
    receiver = VoiceReceiver(SimpleNamespace())
    receiver._ssrc_to_user[_SSRC] = _USER
    adapter._voice_receivers[_GUILD] = receiver
    adapter._voice_text_channels = {_GUILD: 700}
    adapter._voice_clients[_GUILD] = _ConnectedVoiceClient(900)
    adapter._is_allowed_user = MagicMock(return_value=True)
    adapter._reset_voice_timeout = MagicMock()
    return adapter, receiver


async def _transcribed_pcm(adapter: DiscordAdapter, drain: Callable[[], Awaitable[None]]) -> tuple[int, list[int]]:
    """Run *drain* with STT stubbed; return (callback dispatches, PCM length of each converted utterance)."""
    converted: list[int] = []
    adapter._voice_input_callback = callback = AsyncMock()
    with patch("plugins.platforms.discord.voice.receiver.VoiceReceiver.pcm_to_wav",
               side_effect=lambda pcm, path: converted.append(len(pcm))), \
         patch("speech.transcription.transcriber.transcribe_audio",
               return_value={"success": True, "transcript": "what broke on the ingest box"}):
        await drain()
    return callback.await_count, converted


async def _one_poll(adapter: DiscordAdapter, receiver: VoiceReceiver) -> None:
    receiver._running = True
    check = receiver.check_silence

    def once() -> list[tuple[int, bytes]]:
        receiver._running = False
        return check()
    receiver.check_silence = MagicMock(side_effect=once)
    await adapter._voice_listen_loop(_GUILD)


@pytest.mark.asyncio
@pytest.mark.parametrize("join_from,reaching", [
    ("800", []),                                  # another text channel: the buffered speech is dropped
    ("700", [int(0.6 * _BYTES_PER_SECOND)]),     # same channel rejoin keeps it
])
async def test_speech_buffered_across_a_rebind_is_not_stamped_with_the_new_binding(
    join_from: str, reaching: list[int], tmp_path: Path,
) -> None:
    adapter, receiver = _listening_adapter()
    _speak(receiver, 0.6)
    await _voice_join_from(adapter, join_from, tmp_path)
    _fall_silent(receiver)
    assert await _transcribed_pcm(adapter, lambda: _one_poll(adapter, receiver)) == (len(reaching), reaching)


@pytest.mark.asyncio
async def test_speech_spanning_a_rebind_reaches_the_new_channel_without_the_earlier_samples(
    tmp_path: Path,
) -> None:
    adapter, receiver = _listening_adapter()
    _speak(receiver, 0.3)
    await _voice_join_from(adapter, "800", tmp_path)
    _speak(receiver, 0.6)
    _fall_silent(receiver)
    assert await _transcribed_pcm(adapter, lambda: _one_poll(adapter, receiver)) == (1, [int(0.6 * _BYTES_PER_SECOND)])


@pytest.mark.asyncio
async def test_leave_discards_pending_speech() -> None:
    adapter, receiver = _listening_adapter()
    _speak(receiver, 0.6)
    assert await _transcribed_pcm(adapter, lambda: adapter.leave_voice_channel(_GUILD)) == (0, [])


class _ConnectedVoiceClient:
    def __init__(self, channel_id: int) -> None:
        self.channel = SimpleNamespace(id=channel_id)
        self.move_to = AsyncMock(side_effect=lambda channel: setattr(self, "channel", channel))
        self.disconnect = AsyncMock()
        self.is_playing = lambda: False
        self.source = None
        self.stop = MagicMock(side_effect=lambda: setattr(self, "source", None))

    def is_connected(self) -> bool:
        return True


async def _leave_and_rejoin(adapter):
    await adapter.leave_voice_channel(_GUILD)
    new_client = _ConnectedVoiceClient(900)
    channel = SimpleNamespace(id=900, guild=SimpleNamespace(id=_GUILD), connect=AsyncMock(return_value=new_client))
    adapter._client = adapter._client or MagicMock()
    adapter._voice_live_calls = None
    with patch("plugins.platforms.discord.adapter.DISCORD_AVAILABLE", True), patch.object(VoiceReceiver, "start"):
        assert await adapter.join_voice_channel(channel, text_channel_id=700)
    return new_client


@pytest.mark.asyncio
async def test_leave_clears_sdk_registration_during_voice_reconnect():
    adapter, _ = _listening_adapter()
    old = adapter._voice_clients[_GUILD]
    old.is_connected = lambda: False
    sdk_voice_clients = {_GUILD: old}

    async def disconnect(*, force=False):
        if force or old.is_connected():
            sdk_voice_clients.pop(_GUILD)

    old.disconnect = AsyncMock(side_effect=disconnect)
    replacement = _ConnectedVoiceClient(900)

    async def connect():
        if _GUILD in sdk_voice_clients:
            raise RuntimeError('Already connected to a voice channel.')
        return replacement

    channel = SimpleNamespace(id=900, guild=SimpleNamespace(id=_GUILD), connect=connect)
    adapter._client = MagicMock()
    adapter._voice_live_calls = None
    await adapter.leave_voice_channel(_GUILD)
    with patch('plugins.platforms.discord.adapter.DISCORD_AVAILABLE', True), patch.object(VoiceReceiver, 'start'):
        assert await adapter.join_voice_channel(channel, text_channel_id=700)
    old.disconnect.assert_awaited_once_with(force=True)
    assert adapter._voice_clients[_GUILD] is replacement


@pytest.fixture
def chained_call():
    adapter, _ = _listening_adapter()
    channel = SimpleNamespace(send=AsyncMock())
    adapter._client = SimpleNamespace(get_channel=lambda _: channel, get_guild=lambda _: None)
    runner: Any = GatewayVoiceMixin()
    runner._delivery_adapter_for = lambda _: adapter
    runner._canonicalize = MagicMock(return_value=True)
    runner._is_user_authorized_for_source = MagicMock(return_value=True)
    runner._voice_input_source = MagicMock(return_value=SessionSource(
        platform=Platform.DISCORD, chat_id="700", user_id=str(_USER), guild_id=str(_GUILD)))
    runner._reply_anchor_for_event = lambda _: None
    runner._thread_metadata_for_source = lambda *_: None
    runner._reply_will_be_spoken = MagicMock(return_value=True)
    adapter.handle_message = AsyncMock()
    adapter.send_voice = AsyncMock()
    runner._bind_voice_input_callback(adapter)
    return runner, adapter, channel


async def _say_something(adapter):
    receiver = adapter._voice_receivers[_GUILD]
    _speak(receiver, 0.6)
    _fall_silent(receiver)
    with patch.object(VoiceReceiver, "pcm_to_wav"), patch(
        "speech.transcription.transcriber.transcribe_audio",
        return_value={"success": True, "transcript": "check this synthetic sample"},
    ):
        await _one_poll(adapter, receiver)


@pytest.mark.asyncio
async def test_reconnect_during_transcript_echo_does_not_admit_turn(chained_call):
    _, adapter, channel = chained_call
    channel.send.side_effect = lambda *a, **kw: adapter._voice_clients.update({_GUILD: _ConnectedVoiceClient(900)})
    await _say_something(adapter)
    channel.send.assert_awaited_once()
    adapter.handle_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_chained_call_scope_survives_native_admission(chained_call):
    from gateway.session_envelope import _snapshot_native, restore_native

    runner, adapter, _ = chained_call
    runner.config = None
    runner.session_store = SimpleNamespace(_generate_session_key=lambda _: "test-session")
    await _say_something(adapter)
    event = adapter.handle_message.await_args.args[0]
    encoded_source = {**event.source.to_dict(), "is_bot": False}
    restored = restore_native(_snapshot_native(runner, event, None, encoded_source=encoded_source))
    assert runner._voice_event_is_current(restored, adapter)
    adapter._voice_clients[_GUILD] = _ConnectedVoiceClient(900)
    assert not runner._voice_event_is_current(restored, adapter)


@pytest.mark.asyncio
async def test_durable_stale_voice_head_is_cancelled_without_pausing_its_followers(monkeypatch):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway.session_authority import SessionAuthority, initialize_session_authority
    from gateway.session_contract import SessionRef
    from gateway.session_ingress import admit_message, busy_acceptance
    from gateway.session_ingress_context import native_callback
    from hermes_constants import get_hermes_home

    adapter, _ = _listening_adapter()
    monkeypatch.setenv("DISCORD_ALLOWED_USERS", str(_USER))
    monkeypatch.setattr(SessionAuthority, "_schedule", lambda self, ref: None)
    runner = GatewayRunner(GatewayConfig())
    runner.adapters = {Platform.DISCORD: adapter}
    authority = await initialize_session_authority(runner, profile_id="default", instance_id="owner")
    runner._wire_adapter_handlers(adapter)
    source = adapter.build_source(chat_id="700", chat_type="dm", user_id=str(_USER), guild_id=str(_GUILD))

    async def enqueue(message_id, voice=False):
        event = MessageEvent(text=message_id, source=source, message_id=message_id)
        if voice:
            event.message_type = MessageType.VOICE
            event._voice_call_generation = adapter.voice_call_generation(_GUILD)
        accepted = asyncio.get_running_loop().create_future()
        token = cast(Any, busy_acceptance).set(accepted)
        try:
            with native_callback(runner, event, get_hermes_home()):
                task = asyncio.create_task(admit_message(authority, event))
        finally:
            busy_acceptance.reset(token)
        done, _ = await asyncio.wait((accepted, task), timeout=5, return_when=asyncio.FIRST_COMPLETED)
        assert accepted in done, task.result() if task in done else "admission did not commit"
        return task

    waiters = [await enqueue("old voice", voice=True)]
    adapter._voice_clients[_GUILD] = _ConnectedVoiceClient(900)
    waiters += [await enqueue("text"), await enqueue("current voice", voice=True)]
    session_id = runner.session_store.peek_session_id(runner.session_store._generate_session_key(source))
    assert session_id is not None
    ref = SessionRef(authority.profile_id, session_id)
    executed = []

    async def execute(self, ref, live, row):
        executed.append(row["request_id"])
        return None, "completed"

    monkeypatch.setattr(SessionAuthority, "_execute_claimed", execute)
    try:
        await asyncio.wait_for(authority._drain(ref), 5)
        rows = authority.persistence.admissions.list(session_id=session_id, pending_only=False)
        assert [(row.request_id, row.status, row.outcome) for row in rows] == [
            ("old voice", "terminal", "cancelled"),
            ("text", "terminal", "completed"),
            ("current voice", "terminal", "completed"),
        ]
        assert executed == ["text", "current voice"]
        assert not authority.sessions[session_id].pause_notified
        assert await asyncio.wait_for(asyncio.gather(*waiters), 5) == [None, None, None]
    finally:
        for waiter in waiters:
            waiter.cancel()
        await asyncio.gather(*waiters, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [None, "before-synth", "during-synth", "leave", "failed-play", "muted"])
async def test_chained_gateway_final_audio_keeps_its_call(chained_call, change, tmp_path):
    runner, adapter, _ = chained_call
    await _say_something(adapter)
    dispatch = adapter.handle_message.await_args
    assert dispatch is not None
    event = dispatch.args[0]
    requested = tmp_path / "requested.mp3"
    actual = tmp_path / "actual.mp3"
    synthesized = []
    play = adapter.play_in_voice_channel = AsyncMock(return_value=change != "failed-play")

    async def synthesize(fn, *args, **kwargs):
        synthesized.append(True)
        if change == "during-synth":
            await _leave_and_rejoin(adapter)
        elif change == "leave":
            await adapter.leave_voice_channel(_GUILD)
        elif change == "muted":
            runner._reply_will_be_spoken.return_value = False
        actual.write_bytes(b"synthetic audio")
        return json.dumps({"success": True, "file_path": str(actual)})

    if change == "before-synth":
        adapter._voice_clients[_GUILD] = _ConnectedVoiceClient(900)
    with patch("gateway.run_voice.build_auto_tts_output_path", return_value=str(requested)), patch(
        "gateway.run_voice.asyncio.to_thread", side_effect=synthesize
    ), patch("gateway.run_voice.report_voice_reply", new_callable=AsyncMock) as report:
        await runner._send_voice_reply(event, "A synthetic answer")

    assert bool(synthesized) == (change != "before-synth")
    assert play.await_count == (change in (None, "failed-play"))
    adapter.send_voice.assert_not_awaited()
    assert not actual.exists()
    if change == "failed-play":
        assert report.await_args and report.await_args.args[2]
    elif change is not None:
        report.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [None, "rejoin", "leave", "failed-play", "muted"])
async def test_chained_adapter_final_does_not_retarget_after_synthesis(chained_call, change):
    _, adapter, _ = chained_call
    await _say_something(adapter)
    event = adapter.handle_message.await_args.args[0]
    adapter._auto_tts_enabled_chats.add("700")
    play = adapter.play_in_voice_channel = AsyncMock(return_value=change != "failed-play")
    if change == "rejoin":
        adapter._voice_clients[_GUILD] = _ConnectedVoiceClient(900)
    elif change == "leave":
        adapter._voice_clients.clear()
        adapter._voice_text_channels.clear()
    elif change == "muted":
        adapter._auto_tts_enabled_chats.clear()

    receipts = []
    with patch("gateway.platforms.base_auto_tts.report_voice_reply", new_callable=AsyncMock) as report:
        await adapter._play_tts_file(event, "A synthetic answer", "fake.mp3", True, {}, receipts.append)
        if change == "failed-play":
            assert report.await_args and report.await_args.args[2]
    assert play.await_count == (change in (None, "failed-play"))
    adapter.send_voice.assert_not_awaited()
    assert any(item.success for item in receipts) == (change is None)


@pytest.mark.asyncio
async def test_playback_rechecks_call_after_mixer_decode(chained_call):
    _, adapter, _ = chained_call
    mixer = MagicMock(speech_active=False)
    adapter._voice_mixers[_GUILD] = mixer
    adapter._playback_timeout_for_audio = AsyncMock(return_value=1.0)

    async def decode(*args):
        adapter._voice_clients[_GUILD] = _ConnectedVoiceClient(900)
        return b"\x00" * 3840

    with patch("plugins.platforms.discord.adapter.asyncio.to_thread", side_effect=decode):
        assert not await adapter.play_in_voice_channel(_GUILD, "fake.mp3")
    mixer.play_speech.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("playback", ["mixer", "legacy", "legacy-with-installed-mixer"])
async def test_move_revokes_old_speech_before_the_voice_client_changes_channel(playback):
    from plugins.platforms.discord.voice_mixer import FRAME_SIZE, VoiceMixer

    adapter, _ = _listening_adapter()
    adapter._client = MagicMock()
    vc = adapter._voice_clients[_GUILD]
    generation = adapter.voice_call_generation(_GUILD)
    mixer = None
    if playback != "legacy":
        mixer = adapter._voice_mixers[_GUILD] = VoiceMixer()
        mixer.play_speech(b"\x01\x01" * FRAME_SIZE)
    vc.source = mixer if playback == "mixer" else object()

    async def move_to(target):
        assert adapter.voice_call_generation(_GUILD) is None
        if mixer is not None:
            assert not mixer.speech_active
        # Keep the continuous mixer, but do not let a one-shot source cross the move.
        assert vc.source is (mixer if playback == "mixer" else None)
        vc.channel = target

    vc.move_to = AsyncMock(side_effect=move_to)
    target = SimpleNamespace(id=901, guild=SimpleNamespace(id=_GUILD))
    with patch("plugins.platforms.discord.adapter.DISCORD_AVAILABLE", True):
        assert await adapter.join_voice_channel(target, text_channel_id=700)
    vc.move_to.assert_awaited_once_with(target)
    assert adapter.voice_call_generation(_GUILD) not in (None, generation)


@pytest.mark.asyncio
async def test_old_mixer_waiter_does_not_clear_speech_started_after_move(monkeypatch):
    from plugins.platforms.discord.adapter import _voice_mixer_module

    adapter, _ = _listening_adapter()
    adapter._client = MagicMock()
    vc = adapter._voice_clients[_GUILD]
    vm = _voice_mixer_module()
    mixer = vc.source = adapter._voice_mixers[_GUILD] = vm.VoiceMixer()
    pcm = b"\x01\x01" * vm.FRAME_SIZE
    started = asyncio.Event()
    play = mixer.play_speech

    def signal_after_enqueue(*args, **kwargs):
        clip = play(*args, **kwargs)
        started.set()
        return clip

    monkeypatch.setattr(mixer, "play_speech", signal_after_enqueue)
    monkeypatch.setattr(vm, "decode_to_pcm", lambda path: pcm)
    monkeypatch.setattr(adapter, "_playback_timeout_for_audio", AsyncMock(return_value=3.0))
    monkeypatch.setattr("plugins.platforms.discord.adapter.DISCORD_AVAILABLE", True)
    old_playback = asyncio.create_task(adapter.play_in_voice_channel(_GUILD, "fake.mp3"))
    try:
        await asyncio.wait_for(started.wait(), 5)
        target = SimpleNamespace(id=901, guild=SimpleNamespace(id=_GUILD))
        assert await adapter.join_voice_channel(target, text_channel_id=700)
        play(pcm)  # new call output starts before the previous call's waiter wakes
        assert not await asyncio.wait_for(old_playback, 5)
        assert mixer.speech_active
    finally:
        if not old_playback.done():
            old_playback.cancel()
            await asyncio.gather(old_playback, return_exceptions=True)


@pytest.mark.asyncio
async def test_same_text_binding_reconnect_during_stt_drops_the_utterance():
    adapter, _ = _listening_adapter()
    adapter._voice_clients[_GUILD] = _ConnectedVoiceClient(900)
    adapter._voice_receivers[_GUILD] = cast(VoiceReceiver, _OneBatchReceiver())
    callback = adapter._voice_input_callback = AsyncMock()
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()

    def transcribe(_path):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        return {"success": True, "transcript": "check this synthetic sample"}

    with patch.object(VoiceReceiver, "pcm_to_wav"), patch(
        "speech.transcription.transcriber.transcribe_audio", side_effect=transcribe
    ):
        task = asyncio.create_task(adapter._voice_listen_loop(_GUILD))
        try:
            await asyncio.wait_for(started.wait(), 5)
            # This manually driven poll isn't registered with the adapter: cancellation
            # can't mask whether the old generation is actually rejected after STT.
            await _leave_and_rejoin(adapter)
        finally:
            release.set()
            await task
    callback.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("voice_channel,text_channel,source,bound_source,reaching", [
    (900, 800, None, None, []),                                   # same voice channel, other text channel
    (901, 800, None, None, []),                                   # move, other text channel
    (901, 800, {"chat_id": "800"}, {"chat_id": "800"}, []),        # move with the new channel's source
    (900, 700, None, {"chat_id": "700"}, [int(0.6 * _BYTES_PER_SECOND)]),  # same text channel keeps all
], ids=["same-voice-channel", "move", "move-with-source", "same-text-channel"])
async def test_a_programmatic_join_while_connected_applies_the_requested_binding(
    voice_channel: int, text_channel: int, source: dict | None, bound_source: dict | None, reaching: list[int],
) -> None:
    adapter, receiver = _listening_adapter()
    adapter._client = MagicMock()
    adapter._voice_clients[_GUILD] = vc = _ConnectedVoiceClient(900)
    adapter._voice_sources[_GUILD] = {"chat_id": "700"}
    _speak(receiver, 0.6)
    target = SimpleNamespace(id=voice_channel, guild=SimpleNamespace(id=_GUILD))
    with patch("plugins.platforms.discord.adapter.DISCORD_AVAILABLE", True):
        assert await adapter.join_voice_channel(target, text_channel_id=text_channel, source=source)
    assert vc.move_to.await_count == (voice_channel != 900)
    assert adapter._voice_text_channels[_GUILD] == text_channel
    assert adapter._voice_sources.get(_GUILD) == bound_source
    _fall_silent(receiver)
    assert await _transcribed_pcm(adapter, lambda: _one_poll(adapter, receiver)) == (len(reaching), reaching)
