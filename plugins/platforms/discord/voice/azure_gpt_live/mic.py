"""Paced caller audio from Discord capture to the provider.

One 20 ms frame per tick, on the provider's sample clock. Discord sends no
packets while the caller is quiet, so the pump fills those ticks with silence:
GPT-Live needs time to pass on its input timeline to take turns.

The pump does not interpret speech. Local energy only feeds call inactivity,
fresh-speech checks for native cards, and recovery after a damaged request.
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from plugins.platforms.discord.voice_mixer import _require_numpy

from .wire import FRAME_BYTES, audio_append

# 10 s of 24 kHz PCM16 mono, including the receiver's unread backlog. The
# receiver keeps an utterance intact through an event-loop stall and the pump
# sends it back to back, so a second or two behind is a catch-up, not damage.
MAX_PENDING_BYTES = 480_000
QUIET_GAP_SECONDS = 0.35
VOICED_STD = 400
ACTIVITY_RUN_MS = 60


def next_mic_tick(tick: float, now: float) -> float:
    # Keep the sample clock through ordinary jitter. After a stall, silence
    # fill catches up only a few frames at once, not the entire elapsed time.
    return max(tick + .02, now - .06)


def to_foundry(pcm: bytes) -> bytes:
    """Two 48 kHz stereo samples become one 24 kHz mono sample."""
    np = _require_numpy()
    return np.frombuffer(pcm, dtype='<i2').reshape(-1, 4).mean(axis=1).astype('<i2').tobytes()


def voiced_windows(pcm: bytes) -> list[bool]:
    """Per 20 ms window, centered so a DC offset is not treated as speech."""
    np = _require_numpy()
    samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32)
    return [bool(samples[i:i + FRAME_BYTES // 2].std() >= VOICED_STD)
            for i in range(0, len(samples) - FRAME_BYTES // 2 + 1, FRAME_BYTES // 2)]


class MicOverrun(Exception):
    """Caller audio fell more than the bound behind; the request is damaged."""


@dataclass
class CallerActivity:
    """Recent authorized caller voice, measured locally."""

    speech_started: float = float('-inf')
    last_voiced: float = float('-inf')
    _run_ms: int = 0

    def observe(self, pcm: bytes, now: float) -> bool:
        """True when this audio extends a voiced run long enough to count as activity."""
        active = False
        for voiced in voiced_windows(pcm):
            if not voiced:
                self._run_ms = 0
                continue
            if now - self.last_voiced > .10:
                self._run_ms = 0
            if not self._run_ms:
                self.speech_started = now
            self.last_voiced = now
            self._run_ms += 20
            active = active or self._run_ms >= ACTIVITY_RUN_MS
        return active


class MicPump:
    """Send the owner's authorized capture, one frame per tick, until stopped."""

    def __init__(self, bridge, send: Callable[[str], Awaitable[None]], *, recovering: bool,
                 on_activity: Callable[[float], None], on_quiet_gap: Callable[[], None],
                 on_fresh_input: Callable[[], None], running: Callable[[], bool], wake=None):
        self.bridge = bridge
        self.receiver = bridge.receiver
        self.send = send
        self.activity = CallerActivity()
        self._on_activity = on_activity
        self._on_quiet_gap = on_quiet_gap
        self._on_fresh_input = on_fresh_input
        self._running = running
        self._pending = bytearray()
        self._capture = None
        # A standby wake hands over its pre-roll when this pump starts.
        self._wake = wake
        self.damaged_wake = False
        # After a damaged request: discard until a real quiet gap, then admit
        # only silence until a fresh voiced onset.
        self._quiet_since: float | None = None
        self._blank_until_onset = recovering
        self._awaiting_onset = recovering or wake is not None

    def backlog_bytes(self) -> int:
        return len(self._pending) + self.receiver.chained_backlog_bytes(self.bridge.owner) // 4

    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        if self._wake is not None:
            pre_roll, self._capture, self.damaged_wake = await self._wake.finish(take=True)
            self._pending.extend(pre_roll)
            self._blank_until_onset = self._blank_until_onset or self.damaged_wake
        tick = loop.time()
        if self._blank_until_onset:
            self._quiet_since = tick
        while self._running():
            now = loop.time()
            self.bridge._refresh_grants()
            if self._quiet_since is None and (backlog := self.backlog_bytes()) > MAX_PENDING_BYTES:
                raise MicOverrun(f'backlog_ms={backlog // 48} late_ms={round((now - tick) * 1000)}')
            self._collect(now)
            if self._quiet_since is not None and now - self._quiet_since >= QUIET_GAP_SECONDS:
                self._quiet_since = None
                self._on_quiet_gap()
            payload = bytes(self._pending[:FRAME_BYTES])
            del self._pending[:FRAME_BYTES]
            if not self._running():
                return
            if self._awaiting_onset:
                if payload and any(voiced_windows(payload)):
                    self._awaiting_onset = False
                    self._on_fresh_input()
                elif self._blank_until_onset:
                    payload = b''  # Quiet noise must not look like a fresh utterance.
            await self.send(audio_append(payload.ljust(FRAME_BYTES, b'\x00')))
            # Speech captured during an event-loop stall is sent back to back until
            # caught up; pacing it in real time would delay the caller for the rest of the call.
            if len(self._pending) > FRAME_BYTES:
                tick = loop.time()
            else:
                tick = tick + .02 if self._pending else next_mic_tick(tick, loop.time())
            await asyncio.sleep(max(0, tick - loop.time()))

    def _collect(self, now: float) -> None:
        bridge = self.bridge
        epoch, pause, frames = self.receiver.poll_chained_pcm()
        for frame in frames:
            if not bridge._current((bridge.capture_generation, epoch, pause), frame):
                continue
            if self._quiet_since is not None:
                # An open mic can deliver nonzero room noise forever: judge each
                # 20 ms window, and discard the tail of the damaged utterance.
                if frame.pcm is None or (frame.pcm and any(voiced_windows(to_foundry(frame.pcm)))):
                    self._quiet_since = now
                continue
            if frame.pcm is None:
                self._pending.clear()  # The receiver ended this stream.
                continue
            if not frame.pcm:
                continue
            incoming = (epoch, pause, frame.ssrc, frame.user_id)
            if self._wake is not None and self._pending and self._capture != incoming:
                self._pending.clear()  # Wake pre-roll continues only in its own stream.
            pcm = to_foundry(frame.pcm)
            if len(self._pending) + len(pcm) > MAX_PENDING_BYTES:
                raise MicOverrun
            if self.activity.observe(pcm, now):
                self._on_activity(now)
            self._pending.extend(pcm)
            self._capture = incoming
        if self._pending and (self._capture is None or not bridge._speaker_allowed(bridge.owner)
                              or (self._wake is not None and bridge._caller_muted() is not False)
                              or not self.receiver.stream_is_current(*self._capture)):
            self._pending.clear()
