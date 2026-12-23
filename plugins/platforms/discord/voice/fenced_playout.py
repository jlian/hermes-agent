"""Carry classic reply ownership through discord.py's read/reconnect/send loop."""

import asyncio
import logging
import time
from collections.abc import Callable
from contextlib import nullcontext
from contextvars import copy_context

import discord

logger = logging.getLogger(__name__)

# AudioPlayer catches up to its original clock even after a send that was slow
# but did not time out. Pace against actual handoff, not the last attempt.
_MIN_SPEECH_PACKET_SPACING = 0.018


class PlayoutFence:
    def __init__(self, current: Callable[[], bool], *, packet_lock=None):
        self._current = current
        self._context = copy_context()
        self.revoked = False
        self.packet_lock = packet_lock
        # Don't feed guarded speech into the SDK's continuous encoder. Its lookahead
        # could otherwise carry old speech into a later, unguarded ambient frame.
        self.encoder = None

    def current(self) -> bool:
        if not self.revoked and not self._context.copy().run(self._current):
            self.revoked = True
        return not self.revoked

    def rotate(self) -> PlayoutFence:
        """Revoke already-read frames, starting a fresh encoder for later frames."""
        self.revoked = True
        return self._context.copy().run(PlayoutFence, self._current, packet_lock=self.packet_lock)


class FencedPCM(bytes):
    fence: PlayoutFence
    on_send: Callable[[], None] | None

    def __new__(cls, pcm: bytes, fence: PlayoutFence, on_send: Callable[[], None] | None = None):
        frame = super().__new__(cls, pcm)
        frame.fence = fence
        frame.on_send = on_send
        return frame


class FencedVoiceClient(discord.VoiceClient):
    """Use the stock AudioPlayer, packet writer and encryption, with a guarded send seam."""

    _playout_epoch = None
    track_speech_activity = False
    _last_audible_packet = float('-inf')
    _speaking_signal = None

    async def sync_speaking_indicator(self) -> None:
        ws = self._connection.ws
        if not self.is_connected():
            return
        active = time.monotonic() - self._last_audible_packet < .12
        signal = (ws, active)
        if signal == self._speaking_signal:
            return
        try:
            async with asyncio.timeout(.5):
                await ws.speak(discord.SpeakingState.voice if active else discord.SpeakingState.none)
        except (discord.ConnectionClosed, OSError, TimeoutError):
            logger.debug("Discord speaking indicator update failed", exc_info=True)
        else:
            self._speaking_signal = signal

    async def on_voice_state_update(self, data, /) -> None:
        channel_id = data["channel_id"]
        if channel_id is None or int(channel_id) != self.channel.id:
            self._playout_epoch = object()  # even a move away and back on the same socket
        await super().on_voice_state_update(data)

    def send_audio_packet(self, data: bytes, *, encode: bool = True) -> None:
        if not isinstance(data, FencedPCM):
            if self.track_speech_activity and encode:
                samples = memoryview(data).cast('h')
                if samples and (max(samples) > 96 or min(samples) < -96):
                    self._last_audible_packet = time.monotonic()
            return super().send_audio_packet(data, encode=encode)

        pause = _MIN_SPEECH_PACKET_SPACING - (time.monotonic() - getattr(self, '_last_speech_handoff', 0))
        if pause > 0:
            time.sleep(pause)  # SDK sender thread only; not the gateway loop.
        # AudioPlayer already paces PCM on its own thread. Only this frame's final
        # check, encode and nonblocking packet write run on the voice client's loop,
        # where Discord changes its UDP/WS state and the gateway changes turn/mute.
        # A sender-thread check before super() would leave a race during encoding.
        deadline = time.monotonic() + 0.25
        entered_loop = False

        async def send_frame():
            nonlocal entered_loop
            entered_loop = True
            await self._send_fenced(data, deadline)

        send = send_frame()
        try:
            future = asyncio.run_coroutine_threadsafe(send, self.loop)
        except RuntimeError:  # loop closed before the player stopped
            send.close()
            raise
        try:
            future.result(timeout=max(0.0, deadline - time.monotonic()))
        except TimeoutError:
            future.cancel()
            # This one frame missed its deadline. AudioPlayer treats an exception
            # here as fatal and tears down the continuous mixer, dropping the rest
            # of the turn. Never retry an uncertain send; keep draining fresh frames.
            now = time.monotonic()
            if now >= getattr(self, "_next_late_audio_log", 0):
                self._next_late_audio_log = now + 30
                logger.warning("Discord voice frame missed its send deadline (%s); keeping the player running",
                               "after loop entry" if entered_loop else "waiting for loop")

    async def _send_fenced(self, frame: FencedPCM, deadline: float) -> None:
        fence = frame.fence
        if time.monotonic() >= deadline or not fence.current():
            return
        if fence.encoder is None:
            fence.encoder = discord.opus.Encoder()
        opus = fence.encoder.encode(frame, fence.encoder.SAMPLES_PER_FRAME)
        # Narration's worker can revoke while the loop encodes. Serialize the
        # last check and SDK handoff with that revocation, never the encode.
        with fence.packet_lock or nullcontext():
            if time.monotonic() >= deadline or not fence.current():
                return
            # The SDK swallows UDP OSError. Do not replay an uncertain delivery.
            if frame.on_send is not None:
                frame.on_send()
            self._last_speech_handoff = time.monotonic()
            super().send_audio_packet(opus, encode=False)
