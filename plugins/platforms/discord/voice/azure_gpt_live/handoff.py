"""Route each client delegation to Hermes exactly once.

A delegation becomes one of: an answer to the pending native card, a follow-up
for the running Hermes task (the gateway decides steer vs. a tool-free
``by the way`` snapshot), or a new Hermes turn. A spoken promise is not a
handoff; only ``session.delegation.created`` is. Hermes progress and results go
back as ``session.thinking.append`` (quiet facts) and
``session.commentary.append`` (speech), correlated to the delegation ID.
"""
from __future__ import annotations

import asyncio
import logging

from ..foundry_cards import is_spoken_card_reply
from ..foundry_reply import ReplySpeechStream
from .wire import DelegationCreated, commentary_frames

log = logging.getLogger(__name__)
UNBOUND = ('No new caller words reached the backend for this handoff; nothing was started. If the caller '
           'already asked for this, that request is being handled. Otherwise ask them to say the '
           'request in their own words.')
RESUMED = ('The connection to you was reset, but Hermes is still working on the caller\'s earlier request '
           '("{request}"). Its progress and result will arrive here. Do not ask the caller to repeat that request.')
SLASH_IN_VOICE = 'Slash commands are only available in text.'
CARD_FRESH_SPEECH_SECONDS = 4.0
QUIET_UPDATE_SECONDS = 8.0  # A tool start after this much silence is spoken, not just noted.


class Handoffs:
    def __init__(self, bridge, session):
        self.bridge = bridge
        self.session = session
        self.workers: set[asyncio.Task] = set()
        self.reply_stream = ReplySpeechStream()
        self.active_turn = None  # The Hermes turn this session speaks for.
        self.active_delegation: str | None = None  # Its delegation; None for a resumed turn.
        self._followup_running = False
        self._card_speech_through = float('-inf')
        self._update_lock = asyncio.Lock()  # Orders Hermes updates; never blocks mic or reader.

    # -- provider side --------------------------------------------------

    def on_delegation(self, event: DelegationCreated) -> None:
        if event.target != 'client' or not self.session.ledger.claim(event.delegation_id):
            return
        worker = asyncio.create_task(self._handle(event, parent_at_event=self.bridge.pending_turn))
        self.workers.add(worker)
        worker.add_done_callback(self._done)

    def _done(self, worker: asyncio.Task) -> None:
        self.workers.discard(worker)
        if not worker.cancelled() and (exc := worker.exception()) is not None:
            log.warning('Discord Foundry delegation failed (%s)', type(exc).__name__)

    async def cancel(self) -> None:
        workers = tuple(self.workers)
        for worker in workers:
            worker.cancel()
        await asyncio.gather(*workers, return_exceptions=True)

    async def speak(self, delegation_id: str | None, text: str) -> None:
        session = self.session
        for frame in commentary_frames(text):
            if not session.running() or not self.bridge._speaker_allowed(self.bridge.owner):
                return
            await session.send('session.commentary.append', event_id=session.next_event_id('commentary'),
                               delegation_id=delegation_id, content=frame)
            session.last_commentary = session.loop.time()
            session.trace('commentary_sent', delegation_id=delegation_id, content=frame)

    async def _handle(self, event: DelegationCreated, *, parent_at_event) -> None:
        session, bridge = self.session, self.bridge
        opened = session.loop.time()
        while not session.ledger.settled(session.loop.time(), opened):
            await asyncio.sleep(.05)
        generation = bridge._capture_generation()
        if (not session.running() or not generation or not bridge._speaker_allowed(bridge.owner)
                or session.mic_backlogged()):
            return
        bound = session.ledger.bind(event.delegation_id, event.offset_ms, parent_at_event=parent_at_event)
        session.trace('delegation_bound', delegation_id=event.delegation_id, matched=bool(bound.text))
        if not bound.text:
            # Quiet context: GPT-Live repeats handoffs for words it already handed
            # off, and speaking a retry over that was the bridge talking for it.
            await session.send('session.thinking.append', event_id=session.next_event_id('unbound'),
                               delegation_id=bound.delegation_id, content=UNBOUND)
            session.trace('thinking_sent', delegation_id=bound.delegation_id, content=UNBOUND)
            return
        pending = bridge.pending_turn
        if bound.parent is not pending:
            return  # Words spoken during an earlier turn must not reach a later one.
        live = pending is not None and pending[0] == generation and not pending[2].done()
        if live and self._answer_card(bound.text, pending):
            return
        if is_spoken_card_reply(bound.text):
            return  # An expired or used card phrase is not a request.
        if pending is not None:
            if live:
                await self._follow_up(bound, pending, generation)
            return
        if bound.text.startswith('/'):
            await self.speak(bound.delegation_id, SLASH_IN_VOICE)
            return
        await self._new_turn(bound, generation)

    # -- native cards ---------------------------------------------------

    def _answer_card(self, text: str, pending) -> bool:
        """True if a native card for this turn owns the reply, answered or not."""
        bridge, session = self.bridge, self.session
        activity = session.mic.activity if session.mic is not None else None
        for kind in ('approval', 'clarify'):
            attr = f'{kind}_card'
            bound = getattr(bridge, attr)
            if bound is None or bound[0] is not pending or not bound[1].is_pending():
                continue
            _, card, armed_at = bound
            # A provider-only transcript must not borrow speech from before the
            # card was posted, or from a previous answer attempt.
            if (activity is not None and max(armed_at, self._card_speech_through) < activity.speech_started
                    and session.loop.time() - activity.last_voiced < CARD_FRESH_SPEECH_SECONDS):
                self._card_speech_through = activity.speech_started
                if card.answer(text):
                    setattr(bridge, attr, None)
                    session.trace(f'spoken_{kind}_answered')
            return True
        return False

    def _card_waiting(self, pending) -> bool:
        return any(card and card[0] is pending and card[1].is_pending()
                   for card in (self.bridge.approval_card, self.bridge.clarify_card))

    # -- Hermes turns ---------------------------------------------------

    async def _follow_up(self, bound, pending, generation) -> None:
        if self._followup_running:
            return
        if bound.text.startswith('/'):
            await self.speak(bound.delegation_id, SLASH_IN_VOICE)
            return
        bridge, session = self.bridge, self.session
        route = getattr(bridge.adapter, '_foundry_followup_callback', None)
        if not callable(route):
            return

        def is_current():
            return (session.running() and bridge.pending_turn is pending and not pending[2].done()
                    and generation == bridge._capture_generation() and bridge._speaker_allowed(bridge.owner)
                    and not self._card_waiting(pending))

        self._followup_running = True
        try:
            reply = await route(bridge.guild_id, bridge.owner, generation, pending[1], bound.text,
                                is_current=is_current)
            if reply and is_current():
                await self.speak(bound.delegation_id, reply)
        finally:
            self._followup_running = False

    async def _new_turn(self, bound, generation) -> None:
        bridge, session = self.bridge, self.session
        callback = getattr(bridge.adapter, '_voice_input_callback', None)
        if not callable(callback):
            return
        self.reply_stream.reset()
        result = session.loop.create_future()
        owned = bridge.pending_turn = (generation, bound.text, result)
        bridge.context_before = bound.first_start_ms
        self.active_turn, self.active_delegation = owned, bound.delegation_id
        try:
            await callback(bridge.guild_id, bridge.owner, bound.text, consult=True,
                           call_generation=generation, capture_is_current=bridge.current)
        except BaseException:
            self._release(owned)
            raise
        await self._finish_turn(owned, bound.delegation_id)

    def resume_turn(self) -> None:
        """Finish a Hermes turn that outlived the provider session that started it."""
        pending = self.bridge.pending_turn
        if pending is None:
            return
        worker = asyncio.create_task(self._resume(pending))
        self.workers.add(worker)
        worker.add_done_callback(self._done)

    async def _resume(self, pending) -> None:
        session = self.session
        self.active_turn, self.active_delegation = pending, None
        note = RESUMED.format(request=pending[1][:200])
        await session.send('session.thinking.append', event_id=session.next_event_id('resumed'),
                           delegation_id=None, content=note)
        session.trace('thinking_sent', delegation_id=None, content=note)
        # The reseeded provider stays quiet until fresh input; this result is ours to say.
        session.allow_retry_speech = True
        await self._finish_turn(pending, None)

    async def _finish_turn(self, owned, delegation_id: str | None) -> None:
        bridge, session = self.bridge, self.session
        reply = None
        keep = False
        try:
            # Shielded: cancelling this session's worker must not cancel the turn's result.
            reply = await asyncio.shield(owned[2])  # Bounded by the call's work limit, not a second timer.
            if bridge.pending_turn is not owned:
                return
            await self.flush_updates()
            if bridge.pending_turn is not owned:
                return
            session.trace('hermes_reply_ready', delegation_id=delegation_id)
            reply = self.reply_stream.remaining(reply)
        except asyncio.CancelledError:
            # A provider reset does not stop Hermes: the next session resumes this turn.
            keep = session.closing and bridge.pending_turn is owned
            raise
        finally:
            if not keep:
                self._release(owned)
        if reply:
            await self.speak(delegation_id, reply)

    def _release(self, owned) -> None:
        if self.active_turn is owned:
            self.active_turn = self.active_delegation = None
        if self.bridge.pending_turn is owned:
            self.bridge.pending_turn = None

    def _quiet_for(self, seconds: float) -> bool:
        session = self.session
        heard = max(session.last_mouth, session.last_commentary,
                    session.mic.activity.last_voiced if session.mic is not None else float('-inf'))
        return session.loop.time() - heard >= seconds

    async def flush_updates(self) -> None:
        async with self._update_lock:
            await self._send_updates()

    async def _send_updates(self) -> None:
        bridge, session = self.bridge, self.session
        while bridge._turn_updates and session.running():
            owner, kind, content = bridge._turn_updates.popleft()
            wire = self.active_delegation
            if (owner is not bridge.pending_turn or owner is not self.active_turn
                    or owner[0] != bridge._capture_generation() or not bridge._speaker_allowed(bridge.owner)):
                continue
            if kind == 'commentary':
                await self.speak(wire, content)
            elif kind == 'reply_boundary':
                self.reply_stream.reset()
            elif kind == 'reply_snapshot':
                if sentence := self.reply_stream.snapshot(content):
                    await self.speak(wire, sentence)
            elif self._quiet_for(QUIET_UPDATE_SECONDS) and not self._card_waiting(owner):
                await self.speak(wire, content)  # Nobody has heard anything for a while: say the step.
            else:
                await session.send('session.thinking.append', event_id=session.next_event_id('tool-state'),
                                   delegation_id=wire, content=content)
                session.trace('thinking_sent', delegation_id=wire, content=content)
