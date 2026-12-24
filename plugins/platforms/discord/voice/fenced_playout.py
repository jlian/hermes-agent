"""Carry GPT-Live call ownership through discord.py's read/reconnect/send loop."""

import asyncio
import logging
import time
from collections.abc import Callable
from contextvars import copy_context

import discord

logger = logging.getLogger(__name__)


class PlayoutFence:
    def __init__(self, current: Callable[[], bool]):
        self._current = current
        # The mixer checks the fence on discord.py's player thread; run the check in the
        # owner's context so it sees the same call state the owner reserved under.
        self._context = copy_context()
        self.revoked = False

    def current(self) -> bool:
        if not self.revoked and not self._context.copy().run(self._current):
            self.revoked = True
        return not self.revoked


class FencedVoiceClient(discord.VoiceClient):
    """Stock discord.py voice client that marks reconnects and tracks the speaking indicator."""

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
        if self.track_speech_activity and encode:
            samples = memoryview(data).cast('h')
            if samples and (max(samples) > 96 or min(samples) < -96):
                self._last_audible_packet = time.monotonic()
        return super().send_audio_packet(data, encode=encode)
