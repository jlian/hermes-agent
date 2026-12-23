"""One-way, bounded handoff of provider PCM to Discord's mixer thread.

The provider reader calls :meth:`Playout.accept` and never waits: playback runs
on discord.py's sender thread, which drains the committed speech child at 20 ms
per packet. Playback starts with the first complete Discord frame.

GPT-Live paces its output close to real time, so a deep queue means Discord
stopped reading (a paused or reconnecting player), not a normal provider burst.
Two bounds keep that visible and finite:

* Provider silence arriving behind more than ``SILENCE_SLACK_SECONDS`` of queued
  audio is dropped. This shortens a pause; it never removes speech.
* Speech that would exceed ``MAX_QUEUED_SECONDS`` means the queue is already
  that far behind the live model. The stale backlog is dropped as one block,
  reported to the caller of ``accept``, and the fresh audio plays. Arbitrary
  samples are never removed from inside the queue, and the call is never left
  connected but silent.
"""
from __future__ import annotations

from dataclasses import dataclass

from plugins.platforms.discord.voice.grok_audio import upsample_24k_mono_to_48k_stereo
from plugins.platforms.discord.voice_mixer import FRAME_SIZE, _require_numpy

DISCORD_BYTES_PER_SECOND = 48_000 * 2 * 2
MAX_QUEUED_SECONDS = 4.0
SILENCE_SLACK_SECONDS = 0.5
AUDIBLE_LEVEL = 96


def _ms(size: int) -> int:
    return round(size * 1000 / DISCORD_BYTES_PER_SECOND)


@dataclass(frozen=True, slots=True)
class Accepted:
    audible: bool
    queued_ms: int
    dropped_silence_ms: int = 0
    dropped_backlog_ms: int = 0


class Playout:
    """Owns the call's committed speech child for one provider session."""

    def __init__(self, mixer):
        self._mixer = mixer
        self.child = mixer.create_committed_speech(gain=1.0, on_packet=self._handed_off)
        # Absolute byte positions in the child's stream, which advances on clear() too.
        self._accepted = 0
        self._handed = 0
        self._audible_end = 0
        self.peak_bytes = 0

    def _handed_off(self, _begin: int, end: int) -> None:
        # Discord's sender thread; a single int store.
        self._handed = end

    def reserve(self, call_is_current) -> bool:
        return self._mixer.reserve_speech_stream(self.child, call_is_current)

    def stop(self) -> None:
        self._mixer.stop_speech(self.child)

    @property
    def queued_ms(self) -> int:
        return _ms(self.child.buffered_bytes)

    @property
    def draining(self) -> bool:
        """Accepted speech has not yet been handed to the packet writer.

        A sub-frame tail waits for more audio before Discord reads it, so it
        cannot hold a call open on its own.
        """
        return self._handed < self._audible_end and self.child.buffered_bytes >= FRAME_SIZE

    def accept(self, pcm24: bytes) -> Accepted:
        np = _require_numpy()
        size = len(pcm24) * 4
        if not size:
            return Accepted(False, self.queued_ms)
        samples = np.frombuffer(pcm24, dtype='<i2').astype(np.int32)
        voiced = np.flatnonzero(np.abs(samples) > AUDIBLE_LEVEL)
        queued = self.child.buffered_bytes
        if not voiced.size and queued + size > SILENCE_SLACK_SECONDS * DISCORD_BYTES_PER_SECOND:
            return Accepted(False, _ms(queued), dropped_silence_ms=_ms(size))
        dropped = 0
        if queued + size > MAX_QUEUED_SECONDS * DISCORD_BYTES_PER_SECOND:
            dropped = self.child.buffered_bytes
            self.child.clear()  # Advances the child's position; absolute offsets stay valid.
        if voiced.size:
            self._audible_end = self._accepted + 8 * int(voiced[-1]) + 1
        self.child.feed(upsample_24k_mono_to_48k_stereo(pcm24))
        self._accepted += size
        queued = self.child.buffered_bytes
        self.peak_bytes = max(self.peak_bytes, queued)
        return Accepted(bool(voiced.size), _ms(queued), dropped_backlog_ms=_ms(dropped))
