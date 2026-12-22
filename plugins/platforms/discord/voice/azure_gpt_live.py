"""Azure GPT-Live call bridge for a single authorized Discord caller."""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import tempfile
from collections import deque
from datetime import datetime, timezone, UTC
from pathlib import Path
from typing import Callable

from .foundry_cards import is_spoken_card_reply
from .foundry_commentary import LiveCommentaryQueue
from .foundry_standby import StandbyWake, voiced_frame
from .nemotron import ChainedInput

log = logging.getLogger(__name__)
INSTRUCTIONS = """You are Clawsita, a calm, friendly voice assistant for the household.
Speak warmly and naturally, at an unhurried pace. Be clear and direct, not overly cheerful.

Backchannel policy: Use moderate backchannels. Acknowledge naturally without competing with the caller.

Interruption policy: Stop speaking when the caller interrupts. Listen until they finish, then respond to their latest request. Do not resume an answer they have replaced.

Delegation policy:
Backend tools:
- Hermes can run tools, check current information and household systems, and consult the bound Discord thread, memory, and runtime settings.

Delegate to the backend when:
- The request needs a backend capability or careful reasoning.
- While Hermes is working, delegate the caller’s follow-up even if it is a tangent you could normally answer, a correction, or an unclear or tool-dependent request. No special words are required. Open a client delegation and let Hermes decide whether to answer separately, apply a correction, or ask the caller. Never say the running task changed or promise tool work before Hermes confirms.
- The caller explicitly asks Hermes to handle it.
- The caller asks you to change how you speak for this call, such as “speak slower,” “speak faster,” or “be briefer.”
- The caller answers a spoken clarification with the word “answer” followed by the question code. Never answer a clarification for the caller.
- The caller says “approve once” or “deny” followed by an approval code they read from the Discord card. Never supply or guess an approval code or answer for the caller.

Do not delegate when:
The following exceptions apply only when no Hermes request is running.
- You can answer directly, including casual conversation, a story, or a straightforward explanation.
- You can answer from the conversation or a still-current result.
- You need a brief clarification to understand a new request.

Delegate before giving an answer that depends on backend work. Wait for the result.
Do not invent progress or guess the result.
"""
KEY = 'AZURE_GPT_LIVE_API_KEY'
SILENCE = bytes(960)  # 20 ms of 24 kHz PCM16 mono
PLAYOUT_WINDOW = 2 * 192_000
PROMISE_QUIET = 3.0
IDLE_SECONDS = 120.0
IDLE_WARNING_SECONDS = 15.0
DELEGATED_VOICE_LIMIT_SECONDS = 600.0
_PROGRESS_ASIDES = frozenset({"how's it going", 'how is it going', 'any progress', 'any update',
                              'are you still working', "what's the status", 'what is the status'})


def next_mic_tick(tick: float, now: float) -> float:
    # Keep the sample clock through ordinary jitter. After a stall, catch up
    # only a few frames at once, not the entire elapsed wall time.
    return max(tick + .02, now - .06)


def _commentary_frames(text: str):
    # Foundry accepts 500 tokens per append. Bound each frame conservatively
    # by its UTF-8 bytes, not the length of the reply; preserve all its text.
    data = text.encode('utf-8')
    start = 0
    while start < len(data):
        stop = min(start + 500, len(data))
        if stop < len(data):
            boundary = max(data.rfind(b' ', stop - 100, stop), data.rfind(b'\n', stop - 100, stop))
            if boundary >= 0:
                stop = boundary + 1
            while (data[stop] & 0xC0) == 0x80:
                stop -= 1
        yield data[start:stop].decode('utf-8')
        start = stop


class VoiceIdleTimer:
    def __init__(self, now, *, idle_seconds, warning_seconds, work_seconds):
        self.idle_seconds = idle_seconds
        self.warning_seconds = warning_seconds
        self.work_seconds = work_seconds
        self.last_activity = now
        self.busy_since = None
        self.warning_current = False

    def caller_activity(self, now):
        self.last_activity = now
        self.warning_current = False

    def check(self, now, *, busy=False):
        if busy:
            if self.busy_since is None:
                self.busy_since = now
            self.warning_current = False
            if now - self.busy_since >= self.work_seconds:
                return 'work_timeout'
            return None
        if self.busy_since is not None:
            self.busy_since = None
            self.caller_activity(now)
        idle = now - self.last_activity
        if idle >= self.idle_seconds:
            return 'idle_timeout'
        if not self.warning_current and idle >= self.idle_seconds - self.warning_seconds:
            self.warning_current = True
            return 'warn'
        return None


_VOICE_STYLE = {
    'speak slower': 'Use a slower, unhurried speaking pace for the rest of this call.',
    'speak faster': 'Use a quicker but clear speaking pace for the rest of this call.',
    'be briefer': 'Keep spoken replies brief for the rest of this call.',
    'speak normally': 'Return to the original speaking pace and reply length for this call.',
}


def voice_history_readable(channel, member):
    permissions_for = getattr(channel, 'permissions_for', None)
    if not callable(permissions_for) or member is None:
        return False
    perms = permissions_for(member)
    private = callable(getattr(channel, 'is_private', None)) and channel.is_private()
    return (perms.view_channel and perms.read_message_history
            and (not private or perms.manage_threads or channel.get_member(member.id) is not None))


async def seed_visible_history(channel, member, bot_id):
    """The newest visible Discord text, with the same size limits as Desktop."""
    from agent.redact import redact_for_egress
    from .foundry_captions import is_caption_message

    if not voice_history_readable(channel, member):
        return []
    items = []
    budget = 6000
    async for msg in channel.history(limit=50):
        if (msg.is_system() or msg.webhook_id or msg.interaction_metadata or msg.components
                or (msg.author.bot and msg.author.id != bot_id)):
            continue
        if msg.author.id == bot_id and (is_caption_message(msg) or msg.content.startswith(('Joined voice channel ', 'Left voice channel.',
                                                                'Voice will disconnect in about ',
                                                                'Voice disconnected due to inactivity.',
                                                                '**Voice transcript (partial)**'))):
            continue
        text = ' '.join(redact_for_egress(msg.content, urls=True).split())[:1200]
        if not text:
            continue
        if budget < len(text) or len(items) == 24:
            break
        budget -= len(text)
        assistant = msg.author.id == bot_id
        items.append({'type': 'message', 'role': 'assistant' if assistant else 'user',
                      'content': [{'type': 'output_text' if assistant else 'input_text', 'text': text}]})
    return list(reversed(items)) if voice_history_readable(channel, member) else []


def _save_voice_trace(profile_home: Path, started: str, events: list, clean: bool, deployment: str) -> None:
    directory = profile_home / 'voice-transcripts'
    directory.mkdir(mode=0o700, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix='.foundry-', dir=directory)
    temp = Path(name)
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as out:
            json.dump({'started': started, 'model': deployment, 'clean_close': clean, 'events': events},
                      out, ensure_ascii=False)
        temp.replace(temp.with_name(temp.name[1:] + '.json'))
    finally:
        temp.unlink(missing_ok=True)

_WORK_PROMISE = re.compile(
    r"^(?:(?:okay|ok|sure|alright)[,.! ]+)?(?:i'll|i will|let me) "
    r"(?:check|look up|find|search|pull up|look into|verify)\b", re.IGNORECASE)


class BridgeFailure(Exception):
    """Local diagnostic category only, never provider text."""


def private_owner(channel, source):
    user = str((source or {}).get('user_id') or '')
    humans = {str(member.id) for member in channel.members if not member.bot}
    return int(user) if user.isdecimal() and humans == {user} else None


def load_key():
    from dotenv import dotenv_values
    from hermes_constants import get_hermes_home

    path = Path(get_hermes_home()) / '.env'
    return os.environ.get(KEY) or dotenv_values(path, interpolate=False).get(KEY)


def azure_connection(settings):
    endpoint = settings.get('endpoint')
    deployment = settings.get('deployment')
    if not isinstance(endpoint, str) or not re.fullmatch(
        r'https://[a-z0-9][a-z0-9-]*\.openai\.azure\.com/?', endpoint
    ):
        raise RuntimeError('Set discord.azure_gpt_live.endpoint to the HTTPS Azure OpenAI resource origin.')
    if not isinstance(deployment, str) or not deployment.strip():
        raise RuntimeError('Set discord.azure_gpt_live.deployment to the Azure deployment name.')
    return 'wss://' + endpoint.removeprefix('https://').rstrip('/') + '/openai/v1/live/sessions', deployment


def delegation_request(fragments, offset_ms):
    """Collect the latest user utterance near the provider's delegation, not its reply."""
    tail = _delegation_fragments(fragments, offset_ms)
    return ''.join(part[2] for part in tail).strip()


def _delegation_fragments(fragments, offset_ms):
    tail = []
    edge = offset_ms
    for start, end, text in reversed(sorted(fragments, key=lambda part: part[:2])):
        if end > offset_ms + 250:
            continue
        # The provider may finish its acknowledgment before opening the delegation.
        # The silence before the first matched fragment is not an intra-utterance gap.
        if edge - end > (900 if tail else 8_000) or offset_ms - start > 30_000:
            break
        tail.append((start, end, text))
        edge = start
    return list(reversed(tail))


def to_foundry(pcm: bytes) -> bytes:
    """Two 48 kHz stereo samples become one 24 kHz mono sample."""
    from ..voice_mixer import _require_numpy

    np = _require_numpy()
    return np.frombuffer(pcm, dtype='<i2').reshape(-1, 4).mean(axis=1).astype('<i2').tobytes()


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
        self.standby_enabled = isinstance(settings, dict) and settings.get('standby') is True
        receiver._azure_gpt_live = True
        receiver.MIN_SPEECH_DURATION = 0.02  # Send each packet; Foundry decides the speech boundary.
        self.owner = owner
        receiver._foundry_input = self
        self.task = None
        self.ready = asyncio.Event()
        self.stop_requested = asyncio.Event()
        self.current: Callable[[], bool] = lambda: False
        self.transcripts = {'input': [], 'output': []}
        self._consult_input = {}
        self.received_audio = 0
        self.pending_turn: tuple[str, str, asyncio.Future[str]] | None = None
        self._turn_updates = deque(maxlen=32)
        self.context_before = None
        self.clarify_card = None
        self.approval_card = None

    def queue_approval(self, generation, request, card):
        if not card.is_pending() or not self.queue_turn_update(self.owner, generation, request, 'commentary',
                'Hermes is waiting on an approval. Review the command in Discord. The card tells you how to answer by voice.'):
            return False
        self.approval_card = (self.pending_turn, card, asyncio.get_running_loop().time())
        return True

    def queue_clarify(self, generation, request, entry, question):
        from approval.clarify_gateway import get_pending, resolve_spoken_clarify
        from .foundry_cards import SpokenClarify, spoken_code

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

    def recent_voice_context(self, user_id, generation, request):
        pending = self.pending_turn
        if (pending is None or pending[:2] != (generation, request) or not self._speaker_allowed(user_id)
                or generation != self._capture_generation() or self.context_before is None):
            return None
        from agent.redact import redact_for_egress

        rows = [(start, 'Caller', text) for start, end, text in self.transcripts['input']
                if end <= self.context_before and (start, end, text) not in self._consult_input]
        segments = []
        for _, name, text in sorted(rows, key=lambda row: row[0])[-32:]:
            if segments and name == segments[-1][0]:
                segments[-1][1] += text
            else:
                segments.append([name, text])
        lines = '\n'.join(f'{name}: {text.strip()}' for name, text in segments if text.strip())
        if lines:
            return '[Recent voice transcript excerpts; may be incomplete]\n' + redact_for_egress(lines, urls=True)[-1600:]
        return None

    def queue_turn_update(self, user_id, generation, request, kind, text) -> bool:
        pending = self.pending_turn
        if (pending is None or pending[:2] != (generation, request) or pending[2].done()
                or generation != self._capture_generation() or not self._speaker_allowed(user_id)):
            return False
        if kind not in {'thinking', 'commentary', 'reply_boundary', 'reply_snapshot'}:
            return False
        if kind != 'reply_boundary' and (not text.strip() or (kind == 'reply_snapshot' and len(text) > 800)):
            return False
        from agent.redact import redact_for_egress
        content = redact_for_egress(text, urls=True)
        self._turn_updates.append((pending, kind, content[:800] if kind == 'thinking' else content))
        return True

    def complete_turn(self, user_id, generation, request, response, *, interrupted):
        from agent.redact import redact_for_egress

        pending = self.pending_turn
        if (pending is None or pending[:2] != (generation, request) or pending[2].done()
                or generation != self._capture_generation() or not self._speaker_allowed(user_id)):
            return False
        text = '' if interrupted else redact_for_egress(response or '')
        pending[2].set_result(text if text.strip() else 'There is no spoken result. Check the text thread.')
        return True

    def _speaker_allowed(self, user_id):
        return user_id == self.owner and self.current() and super()._speaker_allowed(user_id)

    def _capture_generation(self):
        return super()._capture_generation() if self.current() else None

    def _caller_muted(self):
        state = self.adapter._voice_clients[self.guild_id].channel.voice_states.get(self.owner)
        if state is not None:
            return bool(getattr(state, 'self_mute', False) or getattr(state, 'mute', False))

    async def begin(self, mixer, key):
        generation = self.adapter.voice_call_generation(self.guild_id)
        if not generation or not key or mixer is None:
            raise RuntimeError('Foundry needs a connected call, voice mixer, and API key')
        binding = self.adapter._voice_transport_guard(self.guild_id)
        mute = self.adapter._voice_reply_mutes.get(self.guild_id)
        vc = self.adapter._voice_clients[self.guild_id]
        self.current = lambda: (binding() and self.adapter._voice_receivers.get(self.guild_id) is self.receiver
                                and self.adapter._voice_reply_mutes.get(self.guild_id) is mute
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
        # The socket writer owns capture; delegated turns persist through the gateway.
        return

    async def _run(self, mixer, key):
        loop = asyncio.get_running_loop()
        last_reset = None
        standby = StandbyWake(self, to_foundry) if self.standby_enabled else None
        try:
            while self.current() and not self.stop_requested.is_set():
                outcome = await self._run_session(mixer, key, last_reset=last_reset, standby=standby)
                if outcome is None:
                    return
                # Provider offsets and IDs restart with the socket. Never match new
                # events against fragments, card challenges, or updates from the old one.
                self.transcripts = {'input': [], 'output': []}
                self.context_before = None
                self.approval_card = self.clarify_card = None
                self._turn_updates.clear()
                if outcome == 'standby':
                    assert standby is not None
                    await standby.wake.wait()
                    if not standby.triggered or not self._speaker_allowed(self.owner):
                        return
                    last_reset = None
                    continue
                last_reset = loop.time()
                try:
                    await asyncio.wait_for(self.stop_requested.wait(), timeout=.35)
                except TimeoutError:
                    pass
        finally:
            if standby is not None:
                await standby.finish()
                self.receiver.update_capture_grants(frozenset())

    async def _run_session(self, mixer, key, *, last_reset, standby):
        import numpy as np
        from websockets.asyncio.client import connect
        from websockets.exceptions import ConnectionClosed
        from .grok_audio import upsample_24k_mono_to_48k_stereo
        from .foundry_reply import ReplySpeechStream
        from .foundry_captions import LiveCaptions, send_bound_voice_text
        from gateway.config import load_gateway_config

        queued_bytes = 0
        audible_until = packet_through = 0
        loop = asyncio.get_running_loop()
        def packet_handed_off(begin, end):
            nonlocal packet_through
            packet_through = end

        child = mixer.create_committed_speech(gain=1.0, on_packet=packet_handed_off)
        from hermes_constants import get_hermes_home

        trace_home = get_hermes_home()
        if profile := getattr(self.adapter, '_owner_profile', None):
            from hermes_cli.profiles import get_profile_dir
            trace_home = get_profile_dir(profile)
        bound_text_id = getattr(self.adapter, '_voice_text_channels', {}).get(self.guild_id)
        transcript_client = getattr(self.adapter, '_client', None)
        trace_started = datetime.now(UTC).isoformat()
        trace_clock = loop.time()
        trace_events = []
        transcript_post = None

        def trace(kind, **fields):
            trace_events.append({'type': kind, 'elapsed_ms': round((loop.time() - trace_clock) * 1000), **fields})

        captions = None
        if transcript_client is not None and bound_text_id:
            settings = (await asyncio.to_thread(load_gateway_config)).streaming
            captions = LiveCaptions(transcript_client, self.guild_id, bound_text_id, self.owner,
                                    config=settings, caller_emoji=self.caption_emoji,
                                    is_current=lambda: self.current() and not self.stop_requested.is_set(),
                                    on_post=lambda msg: trace('transcript_posted', message_id=msg.id))

        async def post_idle_notice(kind, content, *, still_relevant=lambda: True):
            try:
                async with asyncio.timeout(2):
                    posted = await send_bound_voice_text(
                        transcript_client, self.guild_id, bound_text_id, self.owner, content,
                        is_current=lambda: self.current() and not self.stop_requested.is_set() and still_relevant(),
                    )
                if posted is not None:
                    trace(kind, message_id=posted.id)
            except Exception as exc:
                log.warning('Discord voice idle notice not confirmed (%s)', type(exc).__name__)

        async def pump_captions(writer):
            while writer.is_current() and not writer.disabled:
                now = loop.time()
                if writer.ready(now):
                    try:
                        async with asyncio.timeout(3):
                            await writer.flush(now)
                    except Exception as exc:
                        # Never resend an ambiguous POST or replace a missing edit target.
                        writer.disabled = True
                        log.warning('Discord voice transcript not confirmed (%s)', type(exc).__name__)
                await asyncio.sleep(.05)

        opened = None
        clean = False
        idle_expired = work_expired = False
        mic_overrun = False
        socket_lost = False
        allow_reset = False
        recovering = last_reset is not None
        retry_notice = None
        started = asyncio.Event()
        woke = standby is not None and standby.task is not None
        recovered_input_seen = not (recovering or woke)
        allow_provider_retry = False
        idle_timer = VoiceIdleTimer(loop.time(), idle_seconds=IDLE_SECONDS,
                                    warning_seconds=IDLE_WARNING_SECONDS, work_seconds=DELEGATED_VOICE_LIMIT_SECONDS)
        idle_warning_post = None
        close_ack = asyncio.Event()
        closing = False
        seen_delegations = set()
        delegates = set()
        followup_running = False
        self._consult_input.clear()
        last_input = 0.0
        consumed_through = -1
        reply_since_input = ''
        promise_version = 0
        commentary = LiveCommentaryQueue()
        reply_stream = ReplySpeechStream()
        append_number = 0
        style_ack = None
        active_progress = None
        last_task_note = ''
        last_mouth = 0.0
        last_output_pcm = float('-inf')
        last_input_words = float('-inf')
        speech_started = last_mic = float('-inf')
        card_mic_through = float('-inf')
        input_run_ms = 0
        held_at = None
        cut = False
        deferred_speech = deque(maxlen=32)

        def confirm_cut():
            nonlocal cut, audible_until
            if held_at is not None and not cut:
                dropped = mixer.cut_reserved_speech(child)
                if dropped is not None:
                    cut = True
                    audible_until = packet_through  # Discarded audio cannot hold a caption open.
                    reply_stream.reset()
                    trace('playback_cut', sent_frames=dropped[0], discarded_bytes=dropped[1])

        def listen_for_talkover(pcm, now):
            nonlocal input_run_ms, held_at, speech_started, last_mic
            # Center each 20 ms window so a PCM DC offset isn't treated as speech.
            samples = np.frombuffer(pcm, dtype='<i2').astype(np.float32)
            for start in range(0, len(samples) - 479, 480):
                if samples[start:start + 480].std() < 400:
                    input_run_ms = 0
                    continue
                if now - last_mic > .10:
                    input_run_ms = 0
                if not input_run_ms:
                    speech_started = now
                last_mic = now
                input_run_ms += 20
                if input_run_ms >= 60:
                    idle_timer.caller_activity(now)
            if (held_at is None and input_run_ms >= 60 and child.sent_frames
                    and (mixer.speech_active or child.buffered_bytes)
                    and mixer.hold_reserved_speech(child)):
                held_at = now
                trace('playback_held')
                if last_input_words >= speech_started - .12:
                    confirm_cut()

        if not self.current() or not mixer.reserve_speech_stream(child, self.current):
            raise RuntimeError('Foundry could not reserve the call mixer')
        try:
            async with connect(self.url, additional_headers={'api-key': key},
                                                      open_timeout=6, close_timeout=1) as ws:
                pending = bytearray()

                def mic_queue_full():
                    # Check before delegating too: an awaited write can delay the
                    # paced loop while TCP reader tasks and Discord capture run on.
                    return len(pending) + self.receiver.chained_backlog_bytes(self.owner) // 4 > 48_000

                def discard_overflow():
                    nonlocal closing, mic_overrun, allow_reset
                    mic_overrun = closing = True
                    allow_reset = last_reset is None or loop.time() - last_reset >= 30
                    self.receiver.update_capture_grants(frozenset())
                    mixer.stop_speech(child)
                    for worker in tuple(delegates):
                        worker.cancel()
                    trace('input_overrun')

                async def send(kind, **fields):
                    # Send whole WebSocket messages, without a control lock that
                    # would keep the mic pump waiting behind a slow control write.
                    async with asyncio.timeout(6):
                        await ws.send(json.dumps({'type': kind, **fields}))

                async def speak(items):
                    nonlocal append_number
                    if held_at is not None:
                        deferred_speech.extend(items)
                        return
                    for delegation_id, reply in items:
                        for frame in _commentary_frames(reply):
                            if closing or self.stop_requested.is_set() or not self._speaker_allowed(self.owner):
                                return
                            append_number += 1
                            await send('session.commentary.append', event_id=f'commentary-{append_number}',
                                       delegation_id=delegation_id, content=frame)
                            trace('commentary_sent', delegation_id=delegation_id, content=frame)

                async def flush_updates():
                    nonlocal append_number, last_task_note
                    while self._turn_updates and not closing and not self.stop_requested.is_set():
                        owner, kind, content = self._turn_updates.popleft()
                        if (owner is not self.pending_turn or active_progress is None
                                or owner[0] != self._capture_generation() or not self._speaker_allowed(self.owner)):
                            continue
                        wire = active_progress
                        if kind == 'commentary':
                            await speak(commentary.say(wire, content, loop.time()))
                        elif kind == 'reply_boundary':
                            reply_stream.reset()
                        elif kind == 'reply_snapshot':
                            if held_at is None and (sentence := reply_stream.snapshot(content)):
                                await speak(commentary.say(wire, sentence, loop.time()))
                        else:
                            last_task_note = content
                            append_number += 1
                            await send('session.thinking.append', event_id=f'tool-state-{append_number}',
                                       delegation_id=wire, content=content)
                            trace('thinking_sent', delegation_id=wire, content=content)

                async def answer_delegation(delegation_id, offset_ms, *, parent_at_event):
                    nonlocal consumed_through, active_progress, last_task_note, append_number, style_ack
                    nonlocal card_mic_through, followup_running
                    # Like Desktop, hold for trailing transcript fragments, with a hard ceiling.
                    deadline = loop.time() + 4
                    await asyncio.sleep(0.3)
                    while loop.time() < deadline and loop.time() - last_input < 0.65:
                        await asyncio.sleep(0.05)
                    generation = self._capture_generation()
                    if (closing or not generation or self.stop_requested.is_set()
                            or not self._speaker_allowed(self.owner) or mic_queue_full()):
                        return
                    fragments = [part for part in self.transcripts['input'] if part[1] > consumed_through]
                    selected = _delegation_fragments(fragments, offset_ms)
                    request = delegation_request(fragments, offset_ms)
                    if not request:
                        log.debug('Foundry delegation did not match (offset=%d input_end=%s)',
                                  offset_ms, max((end for _, end, _ in fragments), default=None))
                    callback = getattr(self.adapter, '_voice_input_callback', None)
                    reply = 'I didn’t get a complete request. Could you say that again?'
                    pending = self.pending_turn
                    parent = next((self._consult_input[part] for part in reversed(selected)
                                   if part in self._consult_input), parent_at_event)
                    if request and parent is not pending:
                        consumed_through = max(consumed_through, selected[-1][1])
                        return  # A delayed follow-up must not become a fresh request.
                    phrase = (request or '').casefold().replace('’', "'").strip(' .?!')
                    style = _VOICE_STYLE.get(phrase.removeprefix('please ').removesuffix(' please').rstrip(','))
                    if style:
                        consumed_through = max(end for _, end, _ in fragments if end <= offset_ms + 250)
                        append_number += 1
                        style_ack = f'voice-style-{append_number}'
                        await send('session.instructions.append', event_id=style_ack,
                                   delegation_id=None, content=style)
                        return
                    if request and request.casefold().strip(' .?!') in {'stop', 'stop talking', 'stop speaking', 'please stop talking'}:
                        consumed_through = max(end for _, end, _ in fragments if end <= offset_ms + 250)
                        trace('spoken_stop', delegation_id=delegation_id)
                        return  # Speech control is not a Hermes request or task cancellation.
                    live_turn = pending is not None and pending[0] == generation and not pending[2].done()
                    if request and live_turn:
                        for kind in ('approval', 'clarify'):
                            attr = f'{kind}_card'
                            bound = getattr(self, attr)
                            if bound is None or bound[0] is not pending or not bound[1].is_pending():
                                continue
                            _, card, armed_at = bound
                            consumed_through = max(end for _, end, _ in fragments if end <= offset_ms + 250)
                            # Do not let a provider-only transcript borrow speech from before
                            # the card was posted, or from a previous answer attempt.
                            if (max(armed_at, card_mic_through) < speech_started
                                    and loop.time() - last_mic < 4):
                                card_mic_through = speech_started
                                if card.answer(request):
                                    setattr(self, attr, None)
                                    trace(f'spoken_{kind}_answered')
                            return  # Unbound speech must not replace the waiting consult.
                    if request and is_spoken_card_reply(request):
                        consumed_through = max(end for _, end, _ in fragments if end <= offset_ms + 250)
                        return  # Expired/used card responses must not become tool requests.
                    if (pending is not None and not pending[2].done() and pending[0] == generation
                            and active_progress is not None and request
                            and request.casefold().replace('’', "'").strip(' .?!') in _PROGRESS_ASIDES):
                        consumed_through = max(end for _, end, _ in fragments if end <= offset_ms + 250)
                        await flush_updates()
                        # The result might have completed during a write. Never let a status
                        # aside replace it or append to a newer request.
                        if self.pending_turn is pending and not pending[2].done() and active_progress is not None:
                            wire = active_progress
                            status = 'Hermes is still working.'
                            if last_task_note:
                                status += ' ' + last_task_note
                            trace('progress_aside', delegation_id=delegation_id)
                            await speak(commentary.say(wire, status, loop.time()))
                        return
                    if pending is not None and request:
                        consumed_through = max(consumed_through, selected[-1][1])
                        if not live_turn or followup_running:
                            return
                        if request.startswith('/'):
                            await speak(commentary.say(delegation_id, 'Slash commands are only available in text.', loop.time()))
                            return
                        route = getattr(self.adapter, '_foundry_followup_callback', None)

                        def is_current():
                            return (not closing and not self.stop_requested.is_set() and self.pending_turn is pending
                                    and not pending[2].done() and generation == self._capture_generation()
                                    and self._speaker_allowed(self.owner)
                                    and not any(card and card[0] is pending and card[1].is_pending()
                                                for card in (self.approval_card, self.clarify_card)))

                        followup_running = True
                        try:
                            reply = await route(self.guild_id, self.owner, generation, pending[1], request,
                                                is_current=is_current) if callable(route) else None
                            if reply and is_current():
                                await speak(commentary.say(delegation_id, reply, loop.time()))
                        finally:
                            followup_running = False
                        return
                    if (request and request.casefold().strip(' .?!') not in {'stop', 'cancel', 'never mind'}
                            and not request.startswith('/') and callback and pending is None):
                        deferred_speech.clear()
                        commentary.keep_only(delegation_id)
                        reply_stream.reset()
                        consumed_through = max(end for _, end, _ in fragments if end <= offset_ms + 250)
                        result = loop.create_future()
                        owned = self.pending_turn = (generation, request, result)
                        self.context_before = selected[0][0]
                        active_progress = delegation_id
                        last_task_note = ''
                        try:
                            await callback(self.guild_id, self.owner, request, consult=True,
                                           call_generation=generation, capture_is_current=self.current)
                            reply = await result  # Bounded by the call, not a second, shorter timer.
                            if self.pending_turn is not owned:
                                return
                            await flush_updates()
                            if self.pending_turn is not owned:
                                return
                            trace('hermes_reply_ready', delegation_id=delegation_id)
                            reply = reply_stream.remaining(reply)
                        finally:
                            if self.pending_turn is owned:
                                active_progress = None
                                self.pending_turn = None
                    elif pending is not None:
                        reply = 'I’m still working on the previous request.'
                    if reply:
                        await speak(commentary.say(delegation_id, reply, loop.time()))

                def delegation_done(task):
                    delegates.discard(task)
                    if not task.cancelled() and (exc := task.exception()) is not None:
                        log.warning('Discord Foundry delegation failed (%s)', type(exc).__name__)

                def spawn(coro):
                    worker = asyncio.create_task(coro)
                    delegates.add(worker)
                    worker.add_done_callback(delegation_done)

                def looks_like_work_promise():
                    spoken = ' '.join(reply_since_input.replace('’', "'").split())
                    return (len(spoken.split()) <= 16 and not any(c in spoken.rstrip('.!') for c in '?.!:')
                            and bool(_WORK_PROMISE.match(spoken)))

                async def cue_missing_delegation(version):
                    await asyncio.sleep(PROMISE_QUIET)
                    if version != promise_version or self.pending_turn is not None:
                        return
                    if not looks_like_work_promise():
                        return
                    end = max((b for _, b, _ in self.transcripts['input']), default=-1)
                    if end <= consumed_through or loop.time() - last_input > 12:
                        return
                    # The assistant's words can justify a retry cue, never admitting work.
                    await speak(commentary.say(None, 'I didn’t get a handoff. Could you say that again?', loop.time()))

                async def receive():
                    nonlocal last_input, last_mouth, reply_since_input, promise_version
                    nonlocal last_output_pcm, last_input_words, style_ack, queued_bytes
                    nonlocal audible_until
                    async for raw in ws:
                        event = json.loads(raw)
                        kind = event['type']
                        if kind == 'session.closed':
                            close_ack.set()
                            return
                        if closing or self.stop_requested.is_set() or not self.current():
                            continue
                        if not recovered_input_seen and (
                                kind in ('session.input_transcript.delta', 'session.delegation.created')
                                or not allow_provider_retry and kind in (
                                    'session.output_audio.delta', 'session.output_transcript.delta')):
                            # A new provider may greet from seeded history. Keep it quiet
                            # until we explicitly request retry speech or receive fresh input.
                            continue
                        if kind == 'session.started':
                            started.set()
                            self.ready.set()
                        elif kind == 'session.instructions.appended':
                            if style_ack is not None and event.get('client_event_id') == style_ack:
                                trace('voice_style_applied')
                                style_ack = None
                        elif kind == 'session.output_audio.delta':
                            audio = base64.b64decode(event['delta'], validate=True)
                            if len(audio) % 2 or len(audio) * 4 > PLAYOUT_WINDOW:
                                raise BridgeFailure('invalid_output_chunk')
                            self.received_audio += len(audio)
                            # The provider can keep sending silence indefinitely.
                            samples = np.frombuffer(audio, dtype='<i2').astype(np.int32)
                            voiced = np.flatnonzero(np.abs(samples) > 96)
                            audible = bool(voiced.size)
                            if audible:
                                last_output_pcm = loop.time()
                            if cut:
                                continue
                            deadline = loop.time() + 5
                            while child.buffered_bytes + len(audio) * 4 > PLAYOUT_WINDOW:
                                if held_at is not None or not self.current() or closing or self.stop_requested.is_set():
                                    break
                                if loop.time() >= deadline:
                                    raise BridgeFailure('playout_stalled')
                                await asyncio.sleep(0.02)
                            if not self.current() or closing or self.stop_requested.is_set() or cut:
                                continue
                            if child.buffered_bytes + len(audio) * 4 > PLAYOUT_WINDOW:
                                # A held player cannot drain. Keep reading the wire so
                                # the transcript can confirm the cut behind this chunk.
                                continue
                            pcm = upsample_24k_mono_to_48k_stereo(audio)
                            end = queued_bytes + len(pcm)
                            queued_bytes = end
                            child.feed(pcm)
                            if audible:
                                audible_until = end - len(pcm) + 8 * int(voiced[-1]) + 1
                                last_mouth = loop.time()
                                commentary.voice_heard(last_mouth)
                        elif kind in ('session.input_transcript.delta', 'session.output_transcript.delta'):
                            side = kind.split('.')[1].removesuffix('_transcript')
                            fragment = (event['start_ms'], event['end_ms'], event['delta'])
                            self.transcripts[side].append(fragment)
                            trace(side, fragment=fragment)
                            if captions is not None:
                                captions.append(side, *fragment)
                            if side == 'input':
                                if self.pending_turn is not None:
                                    self._consult_input[fragment] = self.pending_turn
                                last_input = loop.time()
                                if fragment[2].strip():
                                    last_input_words = last_input
                                    confirm_cut()
                                reply_since_input = ''
                                promise_version += 1
                            else:
                                last_mouth = loop.time()
                                commentary.voice_heard(last_mouth)
                                reply_since_input += event['delta']
                                promise_version += 1
                                # Casual fragments must not look like pending backend work.
                                if looks_like_work_promise():
                                    spawn(cue_missing_delegation(promise_version))
                        elif kind == 'session.delegation.created':
                            delegation = event.get('delegation') or {}
                            delegation_id = delegation.get('id')
                            trace('delegation_created', offset_ms=event.get('offset_ms'),
                                  delegation_id=delegation_id)
                            if (delegation.get('target') == 'client' and isinstance(delegation_id, str)
                                    and delegation_id and delegation_id not in seen_delegations
                                    and type(event.get('offset_ms')) is int):
                                seen_delegations.add(delegation_id)
                                promise_version += 1
                                spawn(answer_delegation(delegation_id, event['offset_ms'], parent_at_event=self.pending_turn))
                        elif kind in ('error', 'session.error'):
                            raise BridgeFailure('provider_error_event')

                from speech.voice.live_policy import voice_section

                live_config = (await asyncio.to_thread(voice_section)).get('gpt_live')
                voice = live_config.get('voice') if isinstance(live_config, dict) else None
                voice = voice.strip().lower() if isinstance(voice, str) else ''
                seed = getattr(self.adapter, '_foundry_seed_history', None)
                history = []
                if callable(seed) and self._speaker_allowed(self.owner):
                    try:
                        async with asyncio.timeout(2):
                            history = await seed(self.guild_id, self.owner)
                    except Exception as exc:
                        log.info('Foundry text seed unavailable (%s)', type(exc).__name__)
                if not self._speaker_allowed(self.owner):
                    raise BridgeFailure('call_changed_before_start')
                instructions = INSTRUCTIONS
                if recovering:
                    instructions += (
                        '\n\nThe previous microphone turn was interrupted and discarded. '
                        'Until the caller speaks again, do not answer or resume anything from the history. '
                        'Your first spoken response should only ask the caller to repeat what they just said. '
                        'After they speak again, answer the new request normally using the conversation context.'
                    )
                await send('session.start', event_id='start', session={
                    'model': self.deployment, 'instructions': instructions,
                    'audio': {'output': {'voice': voice or 'marin'}}, 'delegation': {'type': 'client'},
                    **({'input': history} if history else {}),
                })
                trace('history_seeded', message_count=len(history))
                reader = asyncio.create_task(receive())
                if captions is not None:
                    transcript_post = asyncio.create_task(pump_captions(captions))
                recovered_mic = asyncio.Event()
                wake_retry_wait = False
                pumps = ()

                async def pump_mic():
                    nonlocal recovered_input_seen, wake_retry_wait
                    capture = None
                    if woke and standby is not None:
                        pre_roll, capture, wake_retry_wait = await standby.finish(take=True)
                        pending.extend(pre_roll)
                    tick = loop.time()
                    quiet_since = tick if recovering or wake_retry_wait else None
                    while self.current() and not self.stop_requested.is_set() and not closing:
                        self._refresh_grants()
                        now = loop.time()
                        if quiet_since is None and mic_queue_full():
                            discard_overflow()
                            break
                        epoch, pause, frames = self.receiver.poll_chained_pcm()
                        for frame in frames:
                            if not self._current((self.capture_generation, epoch, pause), frame):
                                continue
                            if quiet_since is not None:
                                if frame.pcm is None or any(frame.pcm):
                                    quiet_since = now
                                continue  # Discard the tail of the interrupted utterance.
                            if frame.pcm:
                                incoming = (epoch, pause, frame.ssrc, frame.user_id)
                                if woke and pending and capture != incoming:
                                    pending.clear()
                                if len(pending) + len(frame.pcm) // 4 > 48_000:
                                    discard_overflow()
                                    break
                                pcm = to_foundry(frame.pcm)
                                listen_for_talkover(pcm, now)
                                pending.extend(pcm)
                                capture = incoming
                            elif frame.pcm is None:
                                pending.clear()
                        if mic_overrun:
                            break
                        if quiet_since is not None and now - quiet_since >= .35:
                            quiet_since = None
                            recovered_mic.set()
                        if pending and (capture is None or not self._speaker_allowed(self.owner)
                                        or (woke and self._caller_muted() is not False)
                                        or not self.receiver.stream_is_current(*capture)):
                            pending.clear()
                        payload = bytes(pending[:len(SILENCE)])
                        del pending[:len(SILENCE)]
                        if not self.current():
                            break
                        if not recovered_input_seen and (voiced_frame(payload) if woke and payload else any(payload)):
                            recovered_input_seen = True
                        await send('session.input_audio.append', audio=base64.b64encode(
                            payload.ljust(len(SILENCE), b'\x00')).decode('ascii'))
                        tick = next_mic_tick(tick, loop.time())
                        await asyncio.sleep(max(0, tick - loop.time()))

                async def pump_control():
                    nonlocal held_at, cut, input_run_ms, retry_notice, idle_warning_post
                    nonlocal idle_expired, work_expired
                    nonlocal allow_provider_retry, closing
                    while self.current() and not self.stop_requested.is_set() and not closing:
                        now = loop.time()
                        if held_at is not None and (
                            (not cut and (now - held_at >= 2.0
                                         or (now - held_at >= 1.35 and now - last_mic >= .3)))
                            or (cut and now - last_mic >= .30 and now - last_output_pcm >= .26)
                        ):
                            if mixer.release_reserved_speech(child):
                                trace('playback_released', confirmed=cut)
                            held_at = None
                            cut = False
                            input_run_ms = 0
                            ready_speech = list(deferred_speech)
                            deferred_speech.clear()
                            await speak(ready_speech)
                        if held_at is None:
                            await speak(commentary.poll(now, utterance_pending=now < last_input + 0.65))
                        await flush_updates()
                        if started.is_set() and recovered_mic.is_set() and retry_notice is None:
                            repeat = 'I missed part of that. Could you repeat it?'
                            if closing or self.stop_requested.is_set() or not self._speaker_allowed(self.owner):
                                return
                            retry_notice = asyncio.create_task(post_idle_notice('mic_retry_posted', repeat))
                            allow_provider_retry = True
                            await send('session.commentary.append', event_id='mic-retry',
                                       delegation_id=None, content=repeat)
                            trace('mic_retry_requested')
                        # Only work owned by this voice call can suspend its idle timer.
                        # The legacy idle policy waits for delegated work and its reply.
                        draining_reply = idle_timer.busy_since is not None and (
                            commentary.has_pending_audio or deferred_speech
                            or (standby is None and packet_through < audible_until)
                        )
                        # Standby also waits for a casual answer, or a retry cue following a damaged
                        # wake. A sub-frame tail alone cannot keep an otherwise idle socket open.
                        standby_busy = standby is not None and (
                            (wake_retry_wait and retry_notice is None) or held_at is not None
                            or now - max(last_mouth, last_input_words, last_mic) < .75
                            or (packet_through < audible_until and child.buffered_bytes >= 3840)
                        )
                        idle_action = idle_timer.check(
                            now, busy=bool(delegates or self.pending_turn is not None or draining_reply or standby_busy),
                        )
                        if idle_action == 'work_timeout':
                            work_expired = True
                            trace('voice_work_timeout')
                            break
                        if idle_action == 'idle_timeout':
                            idle_expired = True
                            if standby is not None:
                                closing = True
                                standby.arm()
                            trace('standby_idle' if standby is not None else 'idle_timeout')
                            break
                        if idle_action == 'warn' and not self.standby_enabled:
                            seconds = round(IDLE_WARNING_SECONDS)
                            unit = 'second' if seconds == 1 else 'seconds'
                            idle_warning_post = asyncio.create_task(post_idle_notice(
                                'idle_warning_posted', f'Voice will disconnect in about {seconds} {unit} due to inactivity. '
                                'Speak to stay connected.', still_relevant=lambda: (
                                    idle_timer.warning_current and not idle_expired
                                    and not delegates and self.pending_turn is None
                                ),
                            ))
                        await asyncio.sleep(.02)

                try:
                    async with asyncio.timeout(6):
                        while not started.is_set() and not reader.done() and not self.stop_requested.is_set():
                            await asyncio.sleep(0.02)
                    if reader.done():
                        await reader
                        return
                    opened = loop.time()
                    idle_timer.caller_activity(opened)
                    pumps = (asyncio.create_task(pump_mic()), asyncio.create_task(pump_control()))
                    done, _ = await asyncio.wait((*pumps, reader), return_when=asyncio.FIRST_COMPLETED)
                    closing = True  # Fence late provider events before awaiting task cleanup.
                    for task in pumps:
                        if task not in done:
                            task.cancel()
                    await asyncio.gather(*pumps, return_exceptions=True)
                    for task in pumps:
                        if task in done:
                            await task
                    if reader.done():
                        await reader
                        if not close_ack.is_set() and self.current() and not self.stop_requested.is_set():
                            raise BridgeFailure('socket_eof')
                    else:
                        closing = True
                        await send('session.close', event_id='close')
                        try:
                            await asyncio.wait_for(close_ack.wait(), timeout=1)
                        except TimeoutError:
                            pass
                    clean = close_ack.is_set()
                finally:
                    closing = True
                    if transcript_post is not None:
                        transcript_post.cancel()
                        await asyncio.gather(transcript_post, return_exceptions=True)
                    for task in pumps:
                        task.cancel()
                    await asyncio.gather(*pumps, return_exceptions=True)
                    reader.cancel()
                    await asyncio.gather(reader, return_exceptions=True)
                    pending_delegates = tuple(delegates)
                    for worker in pending_delegates:
                        worker.cancel()
                    await asyncio.gather(*pending_delegates, return_exceptions=True)
        except Exception as exc:
            if started.is_set() and not (mic_overrun or idle_expired or work_expired
                                         or self.stop_requested.is_set()) and self.current():
                if isinstance(exc, ConnectionClosed):
                    socket_lost = exc.rcvd is None or exc.rcvd.code in (1000, 1001, 1011, 1012, 1013, 1014)
                else:
                    socket_lost = (isinstance(exc, (TimeoutError, OSError))
                                   or isinstance(exc, BridgeFailure) and str(exc) == 'socket_eof')
                if socket_lost:
                    allow_reset = last_reset is None or loop.time() - last_reset >= 30
                    trace('provider_transport_lost')
            log.warning('Discord Azure GPT-Live ended (reason=%s queued_pcm=%d)',
                        str(exc) if isinstance(exc, BridgeFailure) else type(exc).__name__, child.buffered_bytes)
            if not self.ready.is_set():
                raise RuntimeError('Foundry WebSocket did not start') from None
        finally:
            commentary.dispose()
            mixer.stop_speech(child)
            if not (idle_expired and standby is not None):
                self.receiver.update_capture_grants(frozenset())
            if idle_warning_post is not None and not idle_warning_post.done():
                idle_warning_post.cancel()
                await asyncio.gather(idle_warning_post, return_exceptions=True)
            if idle_expired and not self.standby_enabled:
                await post_idle_notice('idle_disconnect_posted', 'Voice disconnected due to inactivity.')
            elif work_expired:
                await post_idle_notice('work_timeout_posted',
                                       'Voice disconnected after waiting too long for a reply. Check this thread for updates.')
            elif (mic_overrun and not allow_reset) or (recovering and not started.is_set()):
                await post_idle_notice('mic_overrun_posted',
                                       'Voice couldn’t recover. Use /voice join to reconnect.')
            elif socket_lost and not allow_reset:
                await post_idle_notice('provider_disconnect_posted',
                                       'Voice lost the provider connection again. Use /voice join to reconnect.')
            elif (started.is_set() and not idle_expired and not allow_reset
                  and self.current() and not self.stop_requested.is_set()):
                await post_idle_notice('provider_disconnect_posted',
                                       'The voice session ended. Use /voice join to reconnect.')
            if retry_notice is not None and not retry_notice.done():
                retry_notice.cancel()
                await asyncio.gather(retry_notice, return_exceptions=True)
            if trace_events:
                try:
                    await asyncio.to_thread(_save_voice_trace, trace_home, trace_started, trace_events, clean, self.deployment)
                except (OSError, ValueError, TypeError) as exc:
                    log.warning('Could not save Foundry voice trace (%s)', type(exc).__name__)
            log.info('Discord Azure GPT-Live finished: opened=%s clean=%s PCM=%d transcript_fragments=%d/%d',
                     opened is not None, clean, self.received_audio, len(self.transcripts['input']),
                     len(self.transcripts['output']))
        if idle_expired and standby is not None:
            return 'standby'
        if (mic_overrun or socket_lost) and allow_reset:
            return 'recover'
