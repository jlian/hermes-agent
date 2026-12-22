"""Local wake detection for an authorized Discord call with no Foundry socket.

Opt in with ``discord.azure_gpt_live.standby: true``. The existing caller-idle
deadline closes Azure, not Discord. An unmute or sustained speech starts a new
provider session; the receiver keeps listening locally while parked.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable

FRAME_BYTES = 960  # 20 ms, 24 kHz mono PCM16
MAX_WAKE_PCM = 40 * FRAME_BYTES  # 800 ms; discard, never send a clipped request


def voiced_frame(pcm: bytes) -> bool:
    import numpy as np

    return bool(np.frombuffer(pcm, dtype='<i2').astype(np.float32).std() >= 400)


class StandbyWake:
    """One loop-owned receiver consumer from idle close through the next handshake."""

    def __init__(self, bridge, convert: Callable[[bytes], bytes]):
        self.bridge = bridge
        self.receiver = bridge.receiver
        self.convert = convert
        self.task: asyncio.Task | None = None
        self.triggered = False
        self.wake = asyncio.Event()
        self.pcm = bytearray()
        self.binding: tuple[int, int, int, int] | None = None
        self.damaged = False
        self.last_mic = float('-inf')
        self.next_offset = 0
        self.was_muted: bool | None = None

    def arm(self) -> None:
        self.receiver.discard_pending()  # Never capture the old provider's unread request tail.
        self.triggered = self.damaged = False
        self.wake.clear()
        self.pcm.clear()
        self.binding = None
        self.last_mic = float('-inf')
        self.was_muted = (self.bridge._caller_muted() if self.bridge._speaker_allowed(self.bridge.owner) else None)
        self.task = asyncio.create_task(self._collect())

    async def _collect(self) -> None:
        try:
            while self.bridge.current() and not self.bridge.stop_requested.is_set():
                self._poll()
                await asyncio.sleep(.02)
        finally:
            self.wake.set()  # Also wake the supervisor when the exact call is revoked.

    def _discard(self) -> None:
        if self.triggered and self.pcm:
            self.damaged = True
        self.pcm.clear()
        self.binding = None

    def _poll(self) -> None:
        bridge = self.bridge
        allowed = bridge._speaker_allowed(bridge.owner)
        muted = bridge._caller_muted() if allowed else None
        if self.was_muted is True and muted is False:
            self.triggered = True
            self.wake.set()
        self.was_muted = muted
        bridge._refresh_grants()
        epoch, pause, frames = self.receiver.poll_chained_pcm()
        if muted is not False or (self.binding and not self.receiver.stream_is_current(*self.binding)):
            self._discard()
        if muted is not False or self.damaged:
            return
        now = asyncio.get_running_loop().time()
        if not self.triggered and now - self.last_mic > .10:
            self._discard()
        for frame in frames:
            if not bridge._current((bridge.capture_generation, epoch, pause), frame):
                continue
            if frame.pcm is None:
                self._discard()
                continue
            if not frame.pcm:
                continue
            binding = (epoch, pause, frame.ssrc, frame.user_id)
            if self.binding and (binding != self.binding or frame.offset != self.next_offset):
                self._discard()
            if self.damaged:
                return
            self._feed(self.convert(frame.pcm), binding, now)
            self.next_offset = frame.offset + len(frame.pcm)

    def _feed(self, pcm: bytes, binding: tuple[int, int, int, int], now: float) -> None:
        for offset in range(0, len(pcm), FRAME_BYTES):
            chunk = pcm[offset:offset + FRAME_BYTES]
            if (not self.triggered or not self.pcm) and not voiced_frame(chunk):
                self.pcm.clear()
                self.binding = None
                continue
            if len(self.pcm) + len(chunk) > MAX_WAKE_PCM:
                self._discard()
                return
            self.pcm.extend(chunk)
            self.binding = binding
            self.last_mic = now
            if len(self.pcm) >= 3 * FRAME_BYTES and not self.triggered:
                self.triggered = True
                self.wake.set()

    async def finish(self, *, take=False):
        if self.task is not None:
            if take:
                self._poll()  # Take the last frames before handing capture to the normal pump.
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
        pcm, binding, damaged = bytes(self.pcm), self.binding, self.damaged
        self.pcm.clear()
        self.binding = None
        return pcm, binding, damaged
