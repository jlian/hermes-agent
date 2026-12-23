"""``FoundryInput``: the Discord call's owner of GPT-Live provider sessions.

The gateway and adapter use this contract: ``begin``/``close``/``ended``/
``poll`` for lifecycle, ``queue_turn_update``/``complete_turn`` for the running
Hermes turn, ``queue_approval``/``queue_clarify`` for native cards, and
``recent_voice_context`` for the turn's channel context. Everything is bound to
the exact caller, call generation and Hermes request that created it.
"""
from __future__ import annotations

import asyncio
import logging
from collections import deque
from typing import Callable

from agent.i18n import t

from ..foundry_captions import send_bound_voice_text
from ..foundry_standby import StandbyWake
from ..nemotron import ChainedInput
from .config import private_owner
from .mic import to_foundry
from .session import Outcome, ProviderSession
from .trace import trace_home

log = logging.getLogger(__name__)
RECOVERY_WINDOW_SECONDS = 30.0
RECONNECT_PAUSE_SECONDS = .35
UPDATE_KINDS = frozenset({'thinking', 'commentary', 'reply_boundary', 'reply_snapshot'})

_NOTICES = {
    Outcome.IDLE: ('idle_disconnect_posted', 'Voice disconnected due to inactivity.'),
    Outcome.WORK_TIMEOUT: ('work_timeout_posted',
                           'Voice disconnected after waiting too long for a reply. Check this thread for updates.'),
    Outcome.RECOVERY_FAILED: ('recovery_failed_posted', 'Voice couldn’t recover. Use /voice join to reconnect.'),
    Outcome.TRANSPORT_LOST: ('provider_disconnect_posted',
                             'Voice lost the provider connection again. Use /voice join to reconnect.'),
    Outcome.PROVIDER_ENDED: ('provider_disconnect_posted', 'The voice session ended. Use /voice join to reconnect.'),
    Outcome.FAILED: ('provider_disconnect_posted', 'The voice session ended. Use /voice join to reconnect.'),
}
_RECOVERABLE = frozenset({Outcome.TRANSPORT_LOST})


class FoundryInput(ChainedInput):
    def __init__(self, adapter, guild_id, receiver, owner, *, url, deployment, caption_emoji=None):
        super().__init__(adapter, guild_id, receiver)
        self.url = url
        self.deployment = deployment
        extra = getattr(getattr(adapter, 'config', None), 'extra', None)
        settings = extra.get('azure_gpt_live') if isinstance(extra, dict) else None
        emojis = settings.get('caption_emojis') if isinstance(settings, dict) else None
        self.caption_emoji = caption_emoji if caption_emoji is not None else (
            emojis.get(str(owner), emojis.get(owner)) if isinstance(emojis, dict) else None
        )
        self.caption_emojis = emojis if isinstance(emojis, dict) else {}
        self.end_notice_posted = False
        self.standby_enabled = isinstance(settings, dict) and settings.get('standby') is True
        receiver._azure_gpt_live = True
        receiver.MIN_SPEECH_DURATION = 0.02  # Send each packet; GPT-Live decides the speech boundary.
        receiver._foundry_input = self
        self.owner = owner
        self.task: asyncio.Task | None = None
        self.ready = asyncio.Event()
        self.stop_requested = asyncio.Event()
        self.current: Callable[[], bool] = lambda: False
        self.session: ProviderSession | None = None
        self.received_audio = 0
        self.pending_turn: tuple[str, str, asyncio.Future[str]] | None = None
        self.pending_reply_frames: deque[str] | None = None
        self._turn_updates = deque(maxlen=32)
        self.context_before = None
        self.clarify_card = None
        self.approval_card = None

    @property
    def transcripts(self) -> dict[str, list]:
        ledger = self.session.ledger if self.session is not None else None
        return {'input': ledger.input if ledger else [], 'output': ledger.output if ledger else []}

    # -- Hermes turn contract -------------------------------------------

    def _owns(self, user_id, generation, request) -> bool:
        pending = self.pending_turn
        return (pending is not None and pending[:2] == (generation, request) and not pending[2].done()
                and generation == self._capture_generation() and self._speaker_allowed(user_id))

    def queue_turn_update(self, user_id, generation, request, kind, text) -> bool:
        if not self._owns(user_id, generation, request) or kind not in UPDATE_KINDS:
            return False
        if kind != 'reply_boundary' and (not text.strip() or (kind == 'reply_snapshot' and len(text) > 800)):
            return False
        from agent.redact import redact_for_egress

        content = redact_for_egress(text, urls=True)
        self._turn_updates.append((self.pending_turn, kind, content[:800] if kind == 'thinking' else content))
        return True

    def complete_turn(self, user_id, generation, request, response, *, interrupted):
        pending = self.pending_turn
        if pending is None or not self._owns(user_id, generation, request):
            return False
        from agent.redact import redact_for_egress

        text = '' if interrupted else redact_for_egress(response or '')
        pending[2].set_result(text if text.strip() else 'There is no spoken result. Check the text thread.')
        return True

    def recent_voice_context(self, user_id, generation, request):
        pending = self.pending_turn
        if (pending is None or pending[:2] != (generation, request) or not self._speaker_allowed(user_id)
                or generation != self._capture_generation() or self.context_before is None
                or self.session is None):
            return None
        from agent.redact import redact_for_egress

        names = {'input': 'Caller', 'output': 'Voice assistant'}
        said = '\n'.join(f'{names[side]}: {text}'
                         for side, text in self.session.ledger.conversation_before(self.context_before))
        if said:
            return ('[Recent voice conversation before this request; transcripts may be incomplete]\n'
                    + redact_for_egress(said, urls=True)[-1600:])
        return None

    def queue_approval(self, generation, request, card):
        if not card.is_pending() or not self.queue_turn_update(
                self.owner, generation, request, 'commentary',
                'Hermes is waiting on an approval. Review the command in Discord. '
                'The card tells you how to answer by voice.'):
            return False
        self.approval_card = (self.pending_turn, card, asyncio.get_running_loop().time())
        return True

    def queue_clarify(self, generation, request, entry, question):
        from approval.clarify_gateway import get_pending, resolve_spoken_clarify
        from ..foundry_cards import SpokenClarify, spoken_code

        if get_pending(entry.clarify_id) is not entry or entry.multi_select:
            return False  # Keep the native card for multi-select.
        owner = self.pending_turn
        code = spoken_code()

        def resolve(answer):
            if self.pending_turn is not owner or generation != self._capture_generation() or not self._speaker_allowed(self.owner):
                return False
            return resolve_spoken_clarify(entry, answer, actor_id=str(self.owner),
                                          extra=getattr(getattr(self.adapter, 'config', None), 'extra', None))

        question = str(question).splitlines()[0][:380] if question else ''
        options = f" Options: {', '.join(map(str, entry.choices))[:220]}." if entry.choices else ''
        if not self.queue_turn_update(self.owner, generation, request, 'commentary',
                                      f'{question}{options} To reply by voice, say: Answer {code}, then your answer.'):
            return False
        self.clarify_card = (owner, SpokenClarify(code, resolve, lambda: get_pending(entry.clarify_id) is entry),
                             asyncio.get_running_loop().time())
        return True

    # -- call binding ---------------------------------------------------

    def _speaker_allowed(self, user_id):
        return user_id == self.owner and self.current()

    def _capture_generation(self):
        return super()._capture_generation() if self.current() else None

    def _caller_muted(self):
        state = self.adapter._voice_clients[self.guild_id].channel.voice_states.get(self.owner)
        if state is not None:
            return bool(getattr(state, 'self_mute', False) or getattr(state, 'mute', False))
        return None

    async def seed_history(self) -> list:
        seed = getattr(self.adapter, '_foundry_seed_history', None)
        if not callable(seed) or not self._speaker_allowed(self.owner):
            return []
        try:
            async with asyncio.timeout(2):
                return await seed(self.guild_id, self.owner)
        except Exception:
            # Discord history is optional context; a call must still start without it.
            log.info('Foundry text seed unavailable', exc_info=True)
            return []

    async def open_captions(self, trace):
        from gateway.config import load_gateway_config
        from ..foundry_captions import LiveCaptions

        client = getattr(self.adapter, '_client', None)
        text_id = getattr(self.adapter, '_voice_text_channels', {}).get(self.guild_id)
        if client is None or not text_id:
            return None
        settings = (await asyncio.to_thread(load_gateway_config)).streaming
        bot_id = getattr(getattr(client, 'user', None), 'id', None)
        return LiveCaptions(client, self.guild_id, text_id, self.owner, config=settings,
                            caller_emoji=self.caption_emoji,
                            assistant_emoji=self.caption_emojis.get(str(bot_id), self.caption_emojis.get(bot_id)),
                            is_current=lambda: self.current() and not self.stop_requested.is_set(),
                            on_post=lambda msg: trace('transcript_posted', message_id=msg.id))

    async def post_notice(self, session, kind, content, *, still_relevant=lambda: True):
        client = getattr(self.adapter, '_client', None)
        text_id = getattr(self.adapter, '_voice_text_channels', {}).get(self.guild_id)
        try:
            async with asyncio.timeout(2):
                posted = await send_bound_voice_text(
                    client, self.guild_id, text_id, self.owner, content,
                    is_current=lambda: self.current() and not self.stop_requested.is_set() and still_relevant(),
                )
            if posted is not None:
                session.trace(kind, message_id=posted.id)
                return True
        except Exception:
            log.warning('Discord voice notice not confirmed', exc_info=True)
        return False

    async def post_left(self, text_id):
        if self.end_notice_posted or not text_id:
            return
        try:
            async with asyncio.timeout(2):
                await send_bound_voice_text(
                    self.adapter._client, self.guild_id, text_id, self.owner, t("gateway.voice.channel_left"),
                    is_current=lambda: self.guild_id not in self.adapter._voice_receivers,
                )
        except Exception:
            log.warning('Discord voice leave notice not confirmed', exc_info=True)

    # -- lifecycle ------------------------------------------------------

    async def begin(self, mixer, key):
        generation = self.adapter.voice_call_generation(self.guild_id)
        if not generation or not key or mixer is None:
            raise RuntimeError('Foundry needs a connected call, voice mixer, and API key')
        binding = self.adapter._voice_transport_guard(self.guild_id)
        mute = self.adapter._voice_reply_mutes.get(self.guild_id)
        vc = self.adapter._voice_clients[self.guild_id]
        # Resolve profile and pairing policy once, before publishing the call grant
        # to the receiver. The audio threads only consult live in-memory state.
        if not super()._speaker_allowed(self.owner):
            raise PermissionError('GPT-Live caller is not authorized for voice capture')
        self.current = lambda: (binding() and self.adapter._voice_receivers.get(self.guild_id) is self.receiver
                                and self.adapter._voice_reply_mutes.get(self.guild_id) is mute
                                and getattr(self.adapter, '_live_gate_version', None) == self.gate_version
                                and self.owner in vc.channel.voice_states
                                and private_owner(vc.channel, {'user_id': self.owner}) == self.owner)
        self.task = asyncio.create_task(self._run(mixer, key))
        readiness = asyncio.create_task(self.ready.wait())
        try:
            async with asyncio.timeout(9):
                await asyncio.wait((self.task, readiness), return_when=asyncio.FIRST_COMPLETED)
            if self.task.done():
                await self.task
                raise RuntimeError('Foundry closed before it was ready')
        finally:
            readiness.cancel()

    async def close(self):
        self.receiver.set_chained_capture()
        if self.task is not None:
            self.stop_requested.set()
            if not self.task.done():
                await asyncio.wait((self.task,), timeout=6)
                if not self.task.done():
                    self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)

    @property
    def ended(self) -> bool:
        return self.task is not None and self.task.done()

    async def poll(self) -> None:
        # The session's mic pump owns capture; delegated turns persist through the gateway.
        return

    async def _run(self, mixer, key):
        loop = asyncio.get_running_loop()
        standby = StandbyWake(self, to_foundry) if self.standby_enabled else None
        last_reset = None
        woke = False
        try:
            while self.current() and not self.stop_requested.is_set():
                outcome = await self._session(mixer, key, last_reset=last_reset, standby=standby, woke=woke)
                if outcome is None:
                    return
                if outcome is Outcome.STANDBY and standby is not None:
                    await standby.wake.wait()
                    if not standby.triggered or not self._speaker_allowed(self.owner):
                        return
                    last_reset, woke = None, True
                    continue
                last_reset, woke = loop.time(), False
                try:
                    await asyncio.wait_for(self.stop_requested.wait(), timeout=RECONNECT_PAUSE_SECONDS)
                except TimeoutError:
                    pass
        finally:
            self.pending_turn = None  # A turn resumed across sessions ends with the call.
            self.pending_reply_frames = None
            if standby is not None:
                await standby.finish()
            self.receiver.update_capture_grants(frozenset())

    async def _session(self, mixer, key, *, last_reset, standby, woke) -> Outcome | None:
        """Run one provider session; the outcome to continue from, or None to end the call."""
        loop = asyncio.get_running_loop()
        recovering = last_reset is not None
        # A previous provider session clears its capture grant. Restore it before the
        # replacement handshake so caller audio is not lost while the new socket starts.
        self._refresh_grants()
        session = self.session = ProviderSession(self, mixer, key, recovering=recovering, standby=standby, woke=woke)
        # Provider offsets and IDs restart with the socket. Never match new events
        # against card challenges or updates from the previous one.
        self.context_before = self.approval_card = self.clarify_card = None
        if self.pending_turn is None:
            self._turn_updates.clear()
        outcome = None
        try:
            outcome = await session.run()
        except RuntimeError:
            if not recovering:
                raise
            outcome = Outcome.RECOVERY_FAILED
        finally:
            if outcome is not Outcome.STANDBY:  # A parked call keeps listening for its wake.
                self.receiver.update_capture_grants(frozenset())
            recover = (outcome in _RECOVERABLE and session.started.is_set()
                       and (last_reset is None or loop.time() - last_reset >= RECOVERY_WINDOW_SECONDS))
            if outcome is not None and not recover and self.current() and not self.stop_requested.is_set():
                notice = _NOTICES.get(outcome)
                if notice is not None:
                    self.end_notice_posted = await self.post_notice(session, *notice)
            await self._save_trace(session)
            log.info('Discord Azure GPT-Live finished: outcome=%s clean=%s PCM=%d transcript_fragments=%d/%d',
                     outcome, session.clean, self.received_audio, len(session.ledger.input),
                     len(session.ledger.output))
        if outcome is Outcome.STANDBY:
            return outcome
        return outcome if recover else None

    async def _save_trace(self, session):
        if not session.trace.events:
            return
        try:
            await asyncio.to_thread(session.trace.save, trace_home(self.adapter), clean=session.clean)
        except (OSError, ValueError, TypeError) as exc:
            log.warning('Could not save Foundry voice trace (%s)', type(exc).__name__)
