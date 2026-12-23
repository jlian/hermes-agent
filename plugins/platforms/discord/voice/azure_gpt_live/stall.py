"""Record what held the gateway while a call was live.

GPT-Live speech is sent from discord.py's player thread, so a busy loop no
longer drops it, but a held loop still delays provider events, handoffs and
captions. A watchdog thread beats the loop every tick. When the loop misses
its beat, the trace keeps the loop thread's stack while it is still blocked.
When the watchdog itself wakes late, the whole interpreter was held (GIL or
CPU), not just the loop.
"""
from __future__ import annotations

import sys
import threading
import time
import traceback

TICK_SECONDS = 0.05
STALL_SECONDS = 0.15
MAX_EVENTS = 60
_STACK_FRAMES = 12


def _stack(thread_id: int) -> list[str]:
    frame = sys._current_frames().get(thread_id)
    if frame is None:
        return []
    return [f'{entry.filename.rpartition("hermes-agent/")[2]}:{entry.lineno} {entry.name}'
            for entry in traceback.extract_stack(frame)[-_STACK_FRAMES:]]


class StallWatch:
    def __init__(self, loop, trace):
        self._loop = loop
        self._trace = trace
        self._loop_thread = threading.get_ident()
        self._beat = time.monotonic()
        self._stop = threading.Event()
        self._events = 0
        self._thread = threading.Thread(target=self._run, name='voice-stall-watch', daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(1)

    def _mark(self) -> None:
        self._beat = time.monotonic()

    def _record(self, kind: str, **fields) -> None:
        if self._events < MAX_EVENTS:
            self._events += 1
            self._trace(kind, **fields)

    def _run(self) -> None:
        stalled_since = None
        while not self._stop.is_set():
            asked = time.monotonic()
            self._loop.call_soon_threadsafe(self._mark)
            self._stop.wait(TICK_SECONDS)
            woke = time.monotonic()
            if woke - asked - TICK_SECONDS > STALL_SECONDS:
                self._record('process_stall', ms=round((woke - asked - TICK_SECONDS) * 1000))
            behind = woke - self._beat
            if behind > STALL_SECONDS and stalled_since is None:
                stalled_since = self._beat
                self._record('loop_stall_stack', stack=_stack(self._loop_thread))
            elif behind <= STALL_SECONDS and stalled_since is not None:
                self._record('loop_stall', ms=round((self._beat - stalled_since) * 1000))
                stalled_since = None
