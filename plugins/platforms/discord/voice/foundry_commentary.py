"""Desktop's LiveCommentaryQueue (apps/desktop/src/lib/voice-live-commentary.ts).

Discord already has a paced loop, so the caller supplies monotonic time and
polls it there rather than running a second timer. Audio/transcript events
mark a reading as started because GPT-Live has no reply-completed event.
"""
from __future__ import annotations

COMMENTARY_QUIET_SECONDS = 0.7
COMMENTARY_START_SECONDS = 2.5
Commentary = tuple[str | None, str]


class LiveCommentaryQueue:
    def __init__(self):
        self._queue: list[Commentary] = []
        self._since: float | None = None
        self._heard = False
        self._last_voice_at = 0.0

    def say(self, delegation_id: str | None, content: str, now: float) -> list[Commentary]:
        item = (delegation_id, content)
        if self._heard:
            self._queue.append(item)
            return []
        if self._since is None:
            self._since = now
        return [item]

    def voice_heard(self, now: float) -> None:
        self._last_voice_at = now
        if self._since is not None:
            self._heard = True

    @property
    def has_pending_audio(self) -> bool:
        return self._since is not None or bool(self._queue)

    def keep_only(self, delegation_id: str | None) -> None:
        self._queue[:] = [item for item in self._queue if item[0] == delegation_id]

    def dispose(self) -> None:
        self._queue.clear()
        self._since = None
        self._heard = False

    def poll(self, now: float, *, utterance_pending: bool) -> list[Commentary]:
        if self._heard:
            if now < self._last_voice_at + COMMENTARY_QUIET_SECONDS or utterance_pending:
                return []
        elif self._since is not None and now < self._since + COMMENTARY_START_SECONDS:
            return []
        self._since = None
        self._heard = False
        if not self._queue:
            return []
        delegation_id = self._queue[0][0]
        batch = ' '.join(text for key, text in self._queue if key == delegation_id)
        self._queue[:] = [item for item in self._queue if item[0] != delegation_id]
        return self.say(delegation_id, batch, now)
