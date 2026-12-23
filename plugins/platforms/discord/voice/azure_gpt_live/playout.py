"""One-way, bounded handoff of provider PCM to Discord's mixer thread.

The provider reader calls :meth:`Playout.accept` and never waits: playback runs
on discord.py's sender thread, which drains the committed speech child at 20 ms
per packet. Playback starts with the first complete Discord frame.

Like Microsoft's GPT-Live samples, speech plays in order and is never skipped.
GPT-Live keeps streaming silence between turns, and its server timeline runs
ahead of the wall clock, so silence that arrives behind more than
``SILENCE_SLACK_SECONDS`` of queued audio is dropped; the reference documents
an omitted range as silence, so this only shortens a pause. Otherwise every
pause would push later speech (and a caller's interruption) further behind.

A backlog past ``MAX_QUEUED_SECONDS`` means Discord stopped reading, so
:meth:`Playout.accept` raises :class:`PlayoutStalled` and the session ends
visibly instead of growing without bound.
"""
from __future__ import annotations

from plugins.platforms.discord.voice.grok_audio import upsample_24k_mono_to_48k_stereo
from plugins.platforms.discord.voice_mixer import FRAME_SIZE, _require_numpy

DISCORD_BYTES_PER_SECOND = 48_000 * 2 * 2
MAX_QUEUED_SECONDS = 30.0
SILENCE_SLACK_SECONDS = 0.5
AUDIBLE_LEVEL = 96


def _ms(size: int) -> int:
    return round(size * 1000 / DISCORD_BYTES_PER_SECOND)


class PlayoutStalled(RuntimeError):
    """Discord has not read the call's speech for longer than the backlog bound."""


class Playout:
    """Owns the call's committed speech child for one provider session."""

    def __init__(self, mixer):
        self._mixer = mixer
        self.child = mixer.create_committed_speech(gain=1.0, on_packet=self._handed_off, direct=True)
        # Absolute byte positions in the child's stream, which advances on clear() too.
        self._accepted = 0
        self._handed = 0
        self._audible_end = 0
        self.peak_bytes = 0
        self.dropped_silence_bytes = 0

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

    def accept(self, pcm24: bytes) -> bool:
        """Queue provider PCM; return whether it carried audible speech."""
        np = _require_numpy()
        size = len(pcm24) * 4
        if not size:
            return False
        queued = self.child.buffered_bytes
        samples = np.frombuffer(pcm24, dtype='<i2').astype(np.int32)
        voiced = np.flatnonzero(np.abs(samples) > AUDIBLE_LEVEL)
        if not voiced.size and queued + size > SILENCE_SLACK_SECONDS * DISCORD_BYTES_PER_SECOND:
            self.dropped_silence_bytes += size
            return False
        if queued + size > MAX_QUEUED_SECONDS * DISCORD_BYTES_PER_SECOND:
            raise PlayoutStalled(f'playout_stalled queued_ms={_ms(queued)}')
        if voiced.size:
            self._audible_end = self._accepted + 8 * int(voiced[-1]) + 1
        self.child.feed(upsample_24k_mono_to_48k_stereo(pcm24))
        self._accepted += size
        self.peak_bytes = max(self.peak_bytes, self.child.buffered_bytes)
        return bool(voiced.size)
