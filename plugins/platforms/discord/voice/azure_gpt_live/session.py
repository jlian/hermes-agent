"""One GPT-Live WebSocket session for a Discord call.

Shape, after the Microsoft GPT-Live samples: one owned socket, one reader, a
paced mic sender, and a control loop. The reader never waits for Discord
playback, caption delivery, or Hermes: audio goes to a bounded FIFO, captions
to their own task, and delegations to their own workers. The session reports
how it ended as an :class:`Outcome`; the bridge decides whether to reconnect.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from enum import StrEnum
from typing import Any

from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed

from . import idle
from .binding import TranscriptLedger
from .config import INSTRUCTIONS, RECOVERY_INSTRUCTIONS
from .handoff import Handoffs
from .idle import IdleAction, VoiceIdleTimer
from .mic import MAX_PENDING_BYTES, MicOverrun, MicPump
from .playout import Playout
from .trace import VoiceTrace
from .wire import (Closed, DelegationCreated, OutputAudio, ProtocolError, ProviderError, Started, Transcript,
                   client_event, parse)

log = logging.getLogger(__name__)
START_TIMEOUT_SECONDS = 6.0
CLOSE_ACK_SECONDS = 1.0
RETRY_PROMPT = 'I missed part of that. Could you repeat it?'
# Close codes a reconnect can fix; others (e.g. 1008 policy) end the call.
_TRANSIENT_CLOSE_CODES = frozenset({1000, 1001, 1011, 1012, 1013, 1014})


class Outcome(StrEnum):
    STOPPED = 'stopped'                # The bridge was asked to close.
    CALL_ENDED = 'call_ended'          # Discord call, caller or binding changed.
    IDLE = 'idle_timeout'
    STANDBY = 'standby'                # Idle with standby on: Azure closes, Discord stays.
    WORK_TIMEOUT = 'work_timeout'
    MIC_OVERRUN = 'mic_overrun'        # Damaged request; recoverable with a fresh session.
    TRANSPORT_LOST = 'transport_lost'  # Socket dropped, or the provider lost its upstream.
    PROVIDER_ENDED = 'provider_ended'  # session.closed for another reason.
    FAILED = 'failed'                  # Protocol or provider error.


class BridgeFailure(Exception):
    """Local diagnostic category only, never provider text."""


class ProviderSession:
    def __init__(self, bridge, mixer, key: str, *, recovering: bool, standby=None, woke: bool = False):
        self.bridge = bridge
        self.key = key
        self.recovering = recovering
        self.standby = standby  # Opt-in StandbyWake: idle parks the call instead of ending it.
        self.woke = woke
        self.loop = asyncio.get_running_loop()
        self.trace = VoiceTrace(self.loop.time, bridge.deployment)
        self.ledger = TranscriptLedger()
        self.playout = Playout(mixer)
        self.handoffs = Handoffs(bridge, self)
        self.started = asyncio.Event()
        self.close_ack = asyncio.Event()
        self.closed_reason: str | None = None
        self.closing = False
        self.clean = False
        self.ws: ClientConnection  # Bound by run() for the session's lifetime.
        self.captions = None
        # A reseeded provider may greet from history. Until fresh caller input,
        # keep it quiet except for the retry prompt we explicitly request.
        self.fresh_input = not (recovering or woke)
        self.allow_retry_speech = False
        self.quiet_gap = asyncio.Event()
        self.retry_notice: asyncio.Task | None = None
        self.idle_warning: asyncio.Task | None = None
        self.last_mouth = self.last_commentary = float('-inf')
        self.idle_timer = VoiceIdleTimer(self.loop.time(), idle_seconds=idle.IDLE_SECONDS,
                                         warning_seconds=idle.IDLE_WARNING_SECONDS,
                                         work_seconds=idle.DELEGATED_VOICE_LIMIT_SECONDS)
        self.mic: MicPump | None = None
        self._sent = 0

    # -- shared helpers -------------------------------------------------

    def running(self) -> bool:
        return not self.closing and not self.bridge.stop_requested.is_set() and self.bridge.current()

    def next_event_id(self, prefix: str) -> str:
        self._sent += 1
        return f'{prefix}-{self._sent}'

    async def send(self, kind: str, **fields) -> None:
        # Whole messages, no shared lock: a slow control write must not hold the mic pump.
        async with asyncio.timeout(6):
            await self.ws.send(client_event(kind, **fields))

    async def _send_raw(self, message: str) -> None:
        async with asyncio.timeout(6):
            await self.ws.send(message)

    def mic_backlogged(self) -> bool:
        return self.mic is not None and self.mic.backlog_bytes() > MAX_PENDING_BYTES

    @property
    def busy(self) -> bool:
        return bool(self.handoffs.workers) or self.bridge.pending_turn is not None

    def _standby_busy(self, now: float) -> bool:
        """Standby also waits for a casual answer, or the retry cue after a damaged wake."""
        if self.standby is None:
            return False
        mic = self.mic
        last_mic = mic.activity.last_voiced if mic is not None else float('-inf')
        return ((mic is not None and mic.damaged_wake and self.retry_notice is None)
                or now - max(self.last_mouth, self.ledger.last_input_at, last_mic) < .75
                or self.playout.draining)

    # -- lifecycle ------------------------------------------------------

    async def run(self) -> Outcome:
        bridge = self.bridge
        if not bridge.current() or not self.playout.reserve(bridge.current):
            raise RuntimeError('Foundry could not reserve the call mixer')
        try:
            async with connect(bridge.url, additional_headers={'api-key': self.key},
                               open_timeout=6, close_timeout=1) as ws:
                self.ws = ws
                return await self._converse()
        except Exception as exc:  # health: allow BLE001 -- every session failure becomes an Outcome the bridge acts on
            outcome = self._classify(exc)
            log.warning('Discord Azure GPT-Live ended (reason=%s queued_ms=%d)',
                        str(exc) if isinstance(exc, (BridgeFailure, ProtocolError)) else type(exc).__name__,
                        self.playout.queued_ms)
            if not self.started.is_set():
                raise RuntimeError('Foundry WebSocket did not start') from None
            return outcome
        finally:
            self.closing = True
            self.playout.stop()
            await self.handoffs.cancel()
            await _cancel(self.idle_warning)
            if self.playout.peak_bytes:
                self.trace('playout_peak', queued_ms=round(self.playout.peak_bytes * 1000 / 192_000))

    def _classify(self, exc: BaseException) -> Outcome:
        if self.bridge.stop_requested.is_set():
            return Outcome.STOPPED
        if not self.bridge.current():
            return Outcome.CALL_ENDED
        if isinstance(exc, ConnectionClosed):
            transient = exc.rcvd is None or exc.rcvd.code in _TRANSIENT_CLOSE_CODES
            return Outcome.TRANSPORT_LOST if transient else Outcome.FAILED
        if isinstance(exc, (TimeoutError, OSError)) or str(exc) == 'socket_eof':
            return Outcome.TRANSPORT_LOST
        return Outcome.FAILED

    async def _converse(self) -> Outcome:
        await self._start()
        reader = asyncio.create_task(self._read())
        started = asyncio.create_task(self.started.wait())
        try:
            async with asyncio.timeout(START_TIMEOUT_SECONDS):
                await asyncio.wait((reader, started), return_when=asyncio.FIRST_COMPLETED)
            if not self.started.is_set():
                await reader
                raise BridgeFailure('closed_before_start')
            self.bridge.ready.set()
            return await self._live(reader)
        finally:
            self.closing = True
            await _cancel(started)
            await _cancel(reader)
            self.clean = self.close_ack.is_set()

    async def _start(self) -> None:
        from speech.voice.live_policy import voice_section

        bridge = self.bridge
        live_config = (await asyncio.to_thread(voice_section)).get('gpt_live')
        voice = live_config.get('voice') if isinstance(live_config, dict) else None
        voice = voice.strip().lower() if isinstance(voice, str) else ''
        history = await bridge.seed_history()
        if not bridge._speaker_allowed(bridge.owner):
            raise BridgeFailure('call_changed_before_start')
        await self.send('session.start', event_id='start', session={
            'model': bridge.deployment,
            'instructions': INSTRUCTIONS + (RECOVERY_INSTRUCTIONS if self.recovering else ''),
            'audio': {'output': {'voice': voice or 'marin'}}, 'delegation': {'type': 'client'},
            **({'input': history} if history else {}),
        })
        self.trace('history_seeded', message_count=len(history))
        self.captions = await self.bridge.open_captions(self.trace)

    async def _live(self, reader: asyncio.Task) -> Outcome:
        self.idle_timer.caller_activity(self.loop.time())
        self.mic = MicPump(self.bridge, self._send_raw, recovering=self.recovering,
                           on_activity=self.idle_timer.caller_activity,
                           on_quiet_gap=self.quiet_gap.set, on_fresh_input=self._fresh_input,
                           running=self.running, wake=self.standby if self.woke else None)
        tasks = {asyncio.create_task(self.mic.run()): 'mic', asyncio.create_task(self._control()): 'control'}
        captions = (asyncio.create_task(self._pump_captions(self.captions))
                    if self.captions is not None else None)
        try:
            done, _ = await asyncio.wait((*tasks, reader), return_when=asyncio.FIRST_COMPLETED)
            self.closing = True  # Fence late provider events before awaiting cleanup.
            first = next(iter(done))
            outcome = await self._finished(first, tasks.get(first, 'reader'))
            await self._close(reader)
            return outcome
        finally:
            self.closing = True
            for task in (*tasks, captions):
                await _cancel(task)
            await _cancel(self.retry_notice)

    async def _finished(self, task: asyncio.Task, name: str) -> Outcome:
        if task.cancelled():
            return Outcome.STOPPED
        exc = task.exception()
        if isinstance(exc, MicOverrun):
            self.trace('input_overrun')
            return Outcome.MIC_OVERRUN
        if exc is not None:
            raise exc
        if name == 'reader':
            if self.close_ack.is_set():
                return Outcome.TRANSPORT_LOST if self.closed_reason == 'connection_lost' else Outcome.PROVIDER_ENDED
            if self.running():
                raise BridgeFailure('socket_eof')
        if name == 'control' and isinstance(task.result(), Outcome):
            return task.result()
        if self.bridge.stop_requested.is_set():
            return Outcome.STOPPED
        return Outcome.CALL_ENDED if not self.bridge.current() else Outcome.STOPPED

    async def _close(self, reader: asyncio.Task) -> None:
        if reader.done():
            return
        try:
            await self.send('session.close', event_id='close')
            await asyncio.wait_for(self.close_ack.wait(), timeout=CLOSE_ACK_SECONDS)
        except (TimeoutError, ConnectionClosed, OSError):
            pass

    # -- provider events ------------------------------------------------

    async def _read(self) -> None:
        handlers: dict[type, Callable[[Any], None]] = {
            Started: self._on_started, Closed: self._on_closed, OutputAudio: self._on_audio,
            Transcript: self._on_transcript, DelegationCreated: self._on_delegation, ProviderError: self._on_error,
        }
        async for raw in self.ws:
            event = parse(raw)
            if event is None:
                continue
            if isinstance(event, Closed):
                self._on_closed(event)
                return
            if not isinstance(event, Started) and (not self.running() or not self._admitted(event)):
                continue
            handlers[type(event)](event)
            if isinstance(event, OutputAudio):
                await asyncio.sleep(0)  # Let control and mic tasks run during an audio burst.

    def _admitted(self, event) -> bool:
        if self.fresh_input:
            return True
        if isinstance(event, (DelegationCreated, ProviderError)) or (
                isinstance(event, Transcript) and event.side == 'input'):
            return isinstance(event, ProviderError)
        return self.allow_retry_speech

    def _on_started(self, _event: Started) -> None:
        self.started.set()

    def _on_closed(self, event: Closed) -> None:
        self.closed_reason = event.reason
        self.close_ack.set()
        self.trace('session_closed', reason=event.reason)

    def _on_audio(self, event: OutputAudio) -> None:
        accepted = self.playout.accept(event.pcm)
        self.bridge.received_audio += len(event.pcm)
        if accepted.audible:
            self.last_mouth = self.loop.time()
        if accepted.dropped_backlog_ms:
            log.warning('Discord GPT-Live playout fell behind; dropped %d ms of queued speech',
                        accepted.dropped_backlog_ms)
            self.trace('playout_overrun', dropped_ms=accepted.dropped_backlog_ms, queued_ms=accepted.queued_ms)
        elif accepted.dropped_silence_ms:
            self.trace('playout_silence_dropped', dropped_ms=accepted.dropped_silence_ms)

    def _on_transcript(self, event: Transcript) -> None:
        now = self.loop.time()
        self.ledger.add(event.side, event.fragment, now=now, parent=self.bridge.pending_turn)
        self.trace(event.side, fragment=event.fragment)
        if self.captions is not None:
            self.captions.append(event.side, *event.fragment)
        if event.side == 'output':
            self.last_mouth = now

    def _on_delegation(self, event: DelegationCreated) -> None:
        self.trace('delegation_created', offset_ms=event.offset_ms, delegation_id=event.delegation_id)
        self.handoffs.on_delegation(event)

    def _on_error(self, event: ProviderError) -> None:
        self.trace('provider_error', code=event.code, correlated=event.client_event_id is not None)
        # A rejected command does not end a started session; an uncorrelated error does.
        if event.client_event_id is None:
            raise BridgeFailure('provider_error_event')
        log.warning('GPT-Live rejected a command (code=%s)', event.code)

    def _fresh_input(self) -> None:
        self.fresh_input = True

    # -- control --------------------------------------------------------

    async def _control(self) -> Outcome | None:
        timer = self.idle_timer
        while self.running():
            now = self.loop.time()
            await self.handoffs.flush_updates()
            if self.quiet_gap.is_set() and self.retry_notice is None and self.started.is_set():
                await self._request_retry()
            # Delegated work also holds the call while its reply finishes playing.
            draining = timer.busy_since is not None and (now - self.last_commentary < 2.5 or self.playout.draining)
            action = timer.check(now, busy=self.busy or draining or self._standby_busy(now))
            if action is IdleAction.WORK_TIMEOUT:
                self.trace('voice_work_timeout')
                return Outcome.WORK_TIMEOUT
            if action is IdleAction.IDLE_TIMEOUT:
                if self.standby is not None:
                    self.closing = True
                    self.standby.arm()
                    self.trace('standby_idle')
                    return Outcome.STANDBY
                self.trace('idle_timeout')
                return Outcome.IDLE
            if action is IdleAction.WARN and self.standby is None:
                self._warn_idle()
            await asyncio.sleep(.02)
        return None

    async def _request_retry(self) -> None:
        if not self.bridge._speaker_allowed(self.bridge.owner):
            return
        self.retry_notice = asyncio.create_task(self.bridge.post_notice(self, 'mic_retry_posted', RETRY_PROMPT))
        self.allow_retry_speech = True
        await self.send('session.commentary.append', event_id='mic-retry', delegation_id=None, content=RETRY_PROMPT)
        self.trace('mic_retry_requested')

    def _warn_idle(self) -> None:
        seconds = round(idle.IDLE_WARNING_SECONDS)
        unit = 'second' if seconds == 1 else 'seconds'
        timer = self.idle_timer
        self.idle_warning = asyncio.create_task(self.bridge.post_notice(
            self, 'idle_warning_posted',
            f'Voice will disconnect in about {seconds} {unit} due to inactivity. Speak to stay connected.',
            still_relevant=lambda: timer.warning_current and not self.busy and not self.closing,
        ))

    async def _pump_captions(self, writer) -> None:
        while writer.is_current() and not writer.disabled:
            now = self.loop.time()
            if writer.ready(now):
                try:
                    await writer.flush(now)
                except Exception:
                    # The writer handles expected transport failures per caption; captions
                    # are best-effort, so stop them rather than end the call.
                    writer.disabled = True
                    log.warning('Discord voice captions stopped', exc_info=True)
            await asyncio.sleep(.05)


async def _cancel(task: asyncio.Task | None) -> None:
    if task is None:
        return
    if not task.done():
        task.cancel()
    await asyncio.gather(task, return_exceptions=True)
