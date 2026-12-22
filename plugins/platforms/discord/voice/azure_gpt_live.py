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
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .foundry_commentary import LiveCommentaryQueue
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
- A correction changes the work already requested.
- The caller explicitly asks Hermes to handle it.
- The caller asks you to change how you speak for this call, such as “speak slower,” “speak faster,” or “be briefer.”
- The caller answers a spoken clarification with the word “answer” followed by the question code. Never answer a clarification for the caller.
- The caller says “approve once” or “deny” followed by an approval code they read from the Discord card. Never supply or guess an approval code or answer for the caller.

Do not delegate when:
- You can answer directly, including casual conversation, a story, or a straightforward explanation.
- You can answer from the conversation or a still-current result.
- You need a brief clarification to understand the request.
- The caller explicitly asks a brief side question while Hermes is working and you can answer without tools. Answer it directly without changing the running task.

Delegate before giving an answer that depends on backend work. Wait for the result.
Do not invent progress or guess the result.
"""
KEY = 'AZURE_GPT_LIVE_API_KEY'
SILENCE = bytes(960)  # 20 ms of 24 kHz PCM16 mono
PLAYOUT_WINDOW = 2 * 192_000
PROMISE_QUIET = 3.0
FIRST_PROGRESS_SECONDS = 12.0
REPEAT_PROGRESS_SECONDS = 20.0
IDLE_SECONDS = 120.0
IDLE_WARNING_SECONDS = 15.0
_PROGRESS_ASIDES = frozenset({"how's it going", 'how is it going', 'any progress', 'any update',
                              'are you still working', "what's the status", 'what is the status'})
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
    from .foundry_captions import TRANSCRIPT_HEADING

    if not voice_history_readable(channel, member):
        return []
    items = []
    budget = 6000
    async for msg in channel.history(limit=50):
        if (msg.is_system() or msg.webhook_id or msg.interaction_metadata or msg.components
                or (msg.author.bot and msg.author.id != bot_id)):
            continue
        if msg.author.id == bot_id and msg.content.startswith(('Joined voice channel ', 'Left voice channel.', TRANSCRIPT_HEADING)):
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
    r"(?:check|look up|find|search|pull up|look into|verify)\b", re.I)
_CORRECTION = re.compile(r'^(?:actually|instead|correction)\b[\s,:]+\S', re.I)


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
    def __init__(self, adapter, guild_id, receiver, owner, *, url, deployment):
        super().__init__(adapter, guild_id, receiver)
        self.url = url
        self.deployment = deployment
        receiver._azure_gpt_live = True
        receiver.MIN_SPEECH_DURATION = 0.02  # Send each packet; Foundry decides the speech boundary.
        self.owner = owner
        receiver._foundry_input = self
        self.task = None
        self.ready = asyncio.Event()
        self.stop_requested = asyncio.Event()
        self.current: Callable[[], bool] = lambda: False
        self.transcripts = {'input': [], 'output': []}
        self.received_audio = 0
        self.pending_turn: tuple[str, str, asyncio.Future[str]] | None = None
        self._turn_updates = deque(maxlen=32)
        from .foundry_captions import PlaybackCaptions
        self.captions = PlaybackCaptions()
        self.context_before = None
        self.clarify_card = None
        self.approval_card = None

    def queue_approval(self, generation, request, card):
        if not card.is_pending() or not self.queue_turn_update(self.owner, generation, request, 'commentary',
                'Hermes is waiting on an approval. Review the command in Discord. The card tells you how to answer by voice.'):
            return False
        self.approval_card = (self.pending_turn, card)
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
        self.clarify_card = (owner, SpokenClarify(code, resolve, lambda: get_pending(entry.clarify_id) is entry))
        return True

    def recent_voice_context(self, user_id, generation, request):
        pending = self.pending_turn
        if (pending is None or pending[:2] != (generation, request) or not self._speaker_allowed(user_id)
                or generation != self._capture_generation() or self.context_before is None):
            return None
        from agent.redact import redact_for_egress

        rows = [(start, 'Caller', text) for start, end, text in self.transcripts['input']
                if end <= self.context_before]
        rows.extend((start, 'Clawsita', text) for start, end, text in self.captions.eligible(self.transcripts['output'])
                    if end <= self.context_before)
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
        self._turn_updates.append((pending, kind, redact_for_egress(text, urls=True)[:800]))
        return True

    def complete_turn(self, user_id, generation, request, response, *, interrupted):
        from agent.redact import redact_for_egress
        from speech.voice.live_delegation import spoken_reply

        pending = self.pending_turn
        if (pending is None or pending[:2] != (generation, request) or pending[2].done()
                or generation != self._capture_generation() or not self._speaker_allowed(user_id)):
            return False
        text = '' if interrupted else spoken_reply(redact_for_egress(response or ''))
        pending[2].set_result(text or 'There is no spoken result. Check the text thread.')
        return True

    def _speaker_allowed(self, user_id):
        return user_id == self.owner and self.current() and super()._speaker_allowed(user_id)

    def _capture_generation(self):
        return super()._capture_generation() if self.current() else None

    async def begin(self, mixer, key):
        generation = self.adapter.voice_call_generation(self.guild_id)
        if not generation or not key or mixer is None:
            raise RuntimeError('Foundry needs a connected call, voice mixer, and API key')
        binding = self.adapter._voice_transport_guard(self.guild_id)
        mute = self.adapter._voice_reply_mutes.get(self.guild_id)
        vc = self.adapter._voice_clients[self.guild_id]
        self.current = lambda: (binding() and self.adapter._voice_reply_mutes.get(self.guild_id) is mute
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
        import numpy as np
        from websockets.asyncio.client import connect
        from ..voice_mixer import CommittedSpeechChild
        from .grok_audio import upsample_24k_mono_to_48k_stereo
        from .foundry_reply import ReplySpeechStream
        from .foundry_captions import SettledCaptionCursor, publish_voice_transcript, recognize_played_pcm

        queued_bytes = 0
        audible_until = packet_through = 0
        timed_chunks = output_chunks = 0
        loop = asyncio.get_running_loop()
        # A local recognizer sees only PCM that crossed the packet fence, not
        # Azure's generated tail nor the caller's microphone.
        last_caption_packet = float('-inf')
        caption_from = 0
        caption_task = None
        caption_attempts = caption_decoded = 0

        def capture_played(pcm):
            nonlocal last_caption_packet
            if output_chunks and not timed_chunks:
                now = loop.time()
                if np.abs(np.frombuffer(pcm, '<i2')[::4].astype(np.int32)).max(initial=0) > 96:
                    last_caption_packet = now
                if now - last_caption_packet < .25:
                    self.captions.capture(pcm)

        async def verify_caption(pcm, fragments):
            nonlocal caption_attempts, caption_decoded
            caption_attempts += 1
            text = await asyncio.to_thread(recognize_played_pcm, bytes(19200) + pcm)
            caption_decoded += bool(text.strip())
            self.captions.confirm_transcript(fragments, text)

        def submit_caption():
            nonlocal caption_from, caption_task
            if caption_task is not None and not caption_task.done():
                return
            pcm = self.captions.take_pcm()
            if not pcm:
                return
            output = self.transcripts['output']
            fragments = output[max(caption_from, len(output) - 48):]
            caption_from = len(output)
            if fragments:
                caption_task = asyncio.create_task(verify_caption(pcm, fragments))

        def packet_handed_off(begin, end):
            nonlocal packet_through
            packet_through = end
            self.captions.packet(begin, end)

        child = CommittedSpeechChild(gain=1.0, on_packet=packet_handed_off, on_pcm=capture_played)
        from hermes_constants import get_hermes_home

        trace_home = get_hermes_home()
        if profile := getattr(self.adapter, '_owner_profile', None):
            from hermes_cli.profiles import get_profile_dir
            trace_home = get_profile_dir(profile)
        bound_text_id = getattr(self.adapter, '_voice_text_channels', {}).get(self.guild_id)
        transcript_client = getattr(self.adapter, '_client', None)
        trace_started = datetime.now(timezone.utc).isoformat()
        trace_clock = loop.time()
        trace_events = []
        caption_cursor = SettledCaptionCursor()
        transcript_post = None
        last_caption_scan = (0, 0)

        def trace(kind, **fields):
            trace_events.append({'type': kind, 'elapsed_ms': round((loop.time() - trace_clock) * 1000), **fields})

        async def post_exchange(batch):
            try:
                async with asyncio.timeout(3):
                    posted = await publish_voice_transcript(
                        transcript_client, self.guild_id, bound_text_id, self.owner, batch,
                        is_current=lambda: self.current() and not self.stop_requested.is_set(),
                    )
                if posted is not None:
                    trace('transcript_posted', message_id=posted.id)
            except Exception as exc:
                log.warning('Discord voice transcript not confirmed (%s)', type(exc).__name__)

        opened = None
        clean = False
        close_ack = asyncio.Event()
        closing = False
        seen_delegations = set()
        delegates = set()
        superseded_requests = set()
        last_input = 0.0
        consumed_through = -1
        omit_consult_audio = False
        reply_since_input = ''
        promise_version = 0
        recovered_input = None
        recovered_wire = None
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
                    self.captions.discard()
                    reply_stream.reset()
                    trace('playback_cut', sent_frames=dropped[0], discarded_bytes=dropped[1])
                    submit_caption()

        def listen_for_talkover(pcm, now):
            nonlocal input_run_ms, held_at, speech_started, last_mic, last_caller_activity, warned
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
                    last_caller_activity = now
                    warned = False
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
                async def send(kind, **fields):
                    async with asyncio.timeout(6):
                        await ws.send(json.dumps({'type': kind, **fields}))

                async def speak(items):
                    nonlocal append_number
                    if held_at is not None:
                        deferred_speech.extend(items)
                        return
                    for delegation_id, reply in items:
                        if closing or self.stop_requested.is_set() or not self._speaker_allowed(self.owner):
                            return
                        append_number += 1
                        await send('session.commentary.append', event_id=f'commentary-{append_number}',
                                   delegation_id=delegation_id, content=reply)
                        trace('commentary_sent', delegation_id=delegation_id, content=reply)

                async def flush_updates():
                    nonlocal append_number, last_task_note
                    while self._turn_updates and not closing and not self.stop_requested.is_set():
                        owner, kind, content = self._turn_updates.popleft()
                        if (owner is not self.pending_turn or active_progress is None
                                or owner[0] != self._capture_generation() or not self._speaker_allowed(self.owner)):
                            continue
                        delegation_id, recovered, _, _ = active_progress
                        wire = recovered_wire if recovered else delegation_id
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

                async def answer_delegation(delegation_id, offset_ms, *, recovered=False):
                    nonlocal consumed_through, active_progress, last_task_note, append_number, style_ack, omit_consult_audio
                    # Like Desktop, hold for trailing transcript fragments, with a hard ceiling.
                    if not recovered:
                        deadline = loop.time() + 4
                        await asyncio.sleep(0.3)
                        while loop.time() < deadline and loop.time() - last_input < 0.65:
                            await asyncio.sleep(0.05)
                    generation = self._capture_generation()
                    if not generation or self.stop_requested.is_set() or not self._speaker_allowed(self.owner):
                        return
                    fragments = [part for part in self.transcripts['input'] if part[1] > consumed_through]
                    request = delegation_request(fragments, offset_ms)
                    if request:
                        for part in _delegation_fragments(fragments, offset_ms):
                            trace('dialogue_omit', side='input', fragment=part)
                    if not request:
                        log.debug('Foundry delegation did not match (offset=%d input_end=%s)',
                                  offset_ms, max((end for _, end, _ in fragments), default=None))
                    callback = getattr(self.adapter, '_voice_input_callback', None)
                    reply = 'I didn’t get a complete request. Could you say that again?'
                    pending = self.pending_turn
                    phrase = (request or '').casefold().replace('’', "'").strip(' .?!')
                    style = _VOICE_STYLE.get(phrase.removeprefix('please ').removesuffix(' please').rstrip(','))
                    if style:
                        consumed_through = max(end for _, end, _ in fragments if end <= offset_ms + 250)
                        if recovered:
                            return
                        append_number += 1
                        style_ack = f'voice-style-{append_number}'
                        await send('session.instructions.append', event_id=style_ack,
                                   delegation_id=None, content=style)
                        return
                    if request and request.casefold().strip(' .?!') in {'stop', 'stop talking', 'stop speaking', 'please stop talking'}:
                        consumed_through = max(end for _, end, _ in fragments if end <= offset_ms + 250)
                        trace('spoken_stop', delegation_id=delegation_id)
                        return  # Speech control is not a Hermes request or task cancellation.
                    approval = self.approval_card
                    if request and approval is not None and approval[0] is pending and approval[1].is_pending():
                        consumed_through = max(end for _, end, _ in fragments if end <= offset_ms + 250)
                        if not recovered and loop.time() - last_mic < 4 and approval[1].answer(request):
                            self.approval_card = None
                            trace('spoken_approval_answered')
                        return
                    if phrase.startswith(('approve once ', 'deny ')):
                        consumed_through = max(end for _, end, _ in fragments if end <= offset_ms + 250)
                        return  # Expired approval tokens must never become prompts or tool requests.
                    card = self.clarify_card
                    if request and card is not None and card[0] is pending and card[1].is_pending():
                        consumed_through = max(end for _, end, _ in fragments if end <= offset_ms + 250)
                        if not recovered and card[1].answer(request):
                            self.clarify_card = None
                            trace('spoken_clarify_answered')
                        return  # Unbound speech must not replace the waiting consult.
                    if (pending is not None and not pending[2].done() and pending[0] == generation
                            and active_progress is not None and request
                            and request.casefold().replace('’', "'").strip(' .?!') in _PROGRESS_ASIDES):
                        consumed_through = max(end for _, end, _ in fragments if end <= offset_ms + 250)
                        await flush_updates()
                        # The result might have completed during a write. Never let a status
                        # aside replace it or append to a newer request.
                        if self.pending_turn is pending and not pending[2].done() and active_progress is not None:
                            active_id, active_recovered, _, _ = active_progress
                            wire = recovered_wire if active_recovered else active_id
                            status = 'Hermes is still working.'
                            if last_task_note:
                                status += ' ' + last_task_note
                            trace('progress_aside', delegation_id=delegation_id)
                            await speak(commentary.say(wire, status, loop.time()))
                        return
                    if pending is not None and phrase.startswith(('quick side question', 'quick aside', 'side question')):
                        consumed_through = max(end for _, end, _ in fragments if end <= offset_ms + 250)
                        await speak(commentary.say(delegation_id,
                            'Hermes is still on the original task. I can check that side question once it finishes.', loop.time()))
                        return
                    if pending is not None and request and _CORRECTION.match(request):
                        reply = 'I’m still working on the previous request.'
                        steer = getattr(self.adapter, '_foundry_steer_callback', None)
                        if (not recovered and not pending[2].done() and pending[0] == generation
                                and callable(steer) and steer(self.guild_id, self.owner, generation, pending[1], request)):
                            consumed_through = max(end for _, end, _ in fragments if end <= offset_ms + 250)
                            reply = 'Got it. I’ve passed the correction to Hermes.'
                        await speak(commentary.say(delegation_id, reply, loop.time()))
                        return
                    if (request and request.casefold().strip(' .?!') not in {'stop', 'cancel', 'never mind'}
                            and request not in superseded_requests and not request.startswith('/') and callback
                            and (pending is None or (not recovered and request != pending[1]))):
                        if pending is not None:
                            # The gateway applies its normal busy policy to the new turn. The old
                            # result must not be spoken even if that turn still finishes in text.
                            superseded_requests.add(pending[1])
                            pending[2].cancel()
                            trace('hermes_request_superseded', delegation_id=delegation_id)
                        deferred_speech.clear()
                        commentary.keep_only(delegation_id)
                        reply_stream.reset()
                        consumed_through = max(end for _, end, _ in fragments if end <= offset_ms + 250)
                        result = loop.create_future()
                        owned = self.pending_turn = (generation, request, result)
                        self.context_before = _delegation_fragments(fragments, offset_ms)[0][0]
                        omit_consult_audio = True
                        for part in self.transcripts['output']:
                            if part[0] >= consumed_through:
                                trace('dialogue_omit', side='output', fragment=part)
                        active_progress = (delegation_id, recovered, loop.time(), 0.0)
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
                        await speak(commentary.say(recovered_wire if recovered else delegation_id, reply, loop.time()))

                def delegation_done(task):
                    delegates.discard(task)
                    if not task.cancelled() and (exc := task.exception()) is not None:
                        log.warning('Discord Foundry delegation failed (%s)', type(exc).__name__)

                def spawn(coro):
                    worker = asyncio.create_task(coro)
                    delegates.add(worker)
                    worker.add_done_callback(delegation_done)

                async def recover_promise(version):
                    nonlocal recovered_input, recovered_wire
                    await asyncio.sleep(PROMISE_QUIET)
                    if version != promise_version or self.pending_turn is not None:
                        return
                    spoken = ' '.join(reply_since_input.replace('’', "'").split())
                    if (len(spoken.split()) > 16 or any(c in spoken.rstrip('.!') for c in '?.!:')
                            or not _WORK_PROMISE.match(spoken)):
                        return
                    end = max((b for _, b, _ in self.transcripts['input']), default=-1)
                    if end <= consumed_through or loop.time() - last_input > 12:
                        return
                    recovered_input, recovered_wire = last_input, None
                    await answer_delegation(None, end, recovered=True)

                async def receive():
                    nonlocal last_input, last_mouth, reply_since_input, promise_version, recovered_wire
                    nonlocal last_output_pcm, last_input_words, style_ack, queued_bytes, timed_chunks, output_chunks
                    nonlocal omit_consult_audio, audible_until
                    async for raw in ws:
                        event = json.loads(raw)
                        kind = event['type']
                        if kind == 'session.closed':
                            close_ack.set()
                            return
                        if closing or self.stop_requested.is_set() or not self.current():
                            continue
                        if kind == 'session.started':
                            self.ready.set()
                        elif kind == 'session.instructions.appended':
                            if style_ack is not None and event.get('client_event_id') == style_ack:
                                trace('voice_style_applied')
                                style_ack = None
                        elif kind == 'session.output_audio.delta':
                            audio = base64.b64decode(event['delta'], validate=True)
                            output_chunks += 1
                            if type(event.get('start_ms')) is int and type(event.get('end_ms')) is int:
                                timed_chunks += 1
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
                            self.captions.feed(queued_bytes, end, event.get('start_ms'), event.get('end_ms'))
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
                            if side == 'input':
                                if (self.pending_turn is None and fragment[0] > consumed_through
                                        and loop.time() - last_input >= .65 and fragment[2].strip()):
                                    omit_consult_audio = False
                                last_input = loop.time()
                                if fragment[2].strip():
                                    last_input_words = last_input
                                    confirm_cut()
                                reply_since_input = ''
                                promise_version += 1
                            else:
                                if omit_consult_audio:
                                    trace('dialogue_omit', side='output', fragment=fragment)
                                last_mouth = loop.time()
                                commentary.voice_heard(last_mouth)
                                reply_since_input += event['delta']
                                promise_version += 1
                                # New fragments invalidate a sleeping check without cancelling any turn.
                                spawn(recover_promise(promise_version))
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
                                if recovered_input == last_input:
                                    recovered_wire = delegation_id  # Same request; never run it twice.
                                    log.debug('Foundry late delegation joined recovered request')
                                    continue
                                spawn(answer_delegation(delegation_id, event['offset_ms']))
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
                await send('session.start', event_id='start', session={
                    'model': self.deployment, 'instructions': INSTRUCTIONS,
                    'audio': {'output': {'voice': voice or 'marin'}}, 'delegation': {'type': 'client'},
                    **({'input': history} if history else {}),
                })
                trace('history_seeded', message_count=len(history))
                reader = asyncio.create_task(receive())
                pending = bytearray()
                capture = None
                try:
                    async with asyncio.timeout(6):
                        while not self.ready.is_set() and not reader.done():
                            await asyncio.sleep(0.02)
                    if reader.done():
                        await reader
                        return
                    self._refresh_grants()
                    opened = loop.time()
                    tick = opened
                    last_caller_activity = opened
                    warned = False
                    while self.current() and not self.stop_requested.is_set() and not reader.done():
                        self._refresh_grants()
                        now = loop.time()
                        if now - last_caption_packet >= .65:
                            submit_caption()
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
                        if held_at is None and active_progress is not None and self.pending_turn and not self.pending_turn[2].done():
                            delegation_id, recovered, started, last_progress = active_progress
                            if (now >= max(started, last_input, last_mouth) + FIRST_PROGRESS_SECONDS
                                    and (not last_progress or now >= last_progress + REPEAT_PROGRESS_SECONDS)
                                    and self._speaker_allowed(self.owner)):
                                active_progress = (delegation_id, recovered, started, now)
                                append_number += 1
                                await send('session.thinking.append', event_id=f'progress-{append_number}',
                                           delegation_id=recovered_wire if recovered else delegation_id,
                                           content='The user’s task is still running. Say in one short sentence '
                                           'that you are still working on it. Do not guess the result or call a tool.')
                        epoch, pause, frames = self.receiver.poll_chained_pcm()
                        for frame in frames:
                            if frame.pcm and self._current((self.capture_generation, epoch, pause), frame):
                                if len(pending) + len(frame.pcm) // 4 > 48_000:
                                    raise BridgeFailure('input_overrun')
                                pcm = to_foundry(frame.pcm)
                                listen_for_talkover(pcm, now)
                                pending.extend(pcm)
                                capture = (epoch, pause, frame.ssrc, frame.user_id)
                            elif frame.pcm is None:
                                pending.clear()
                        idle = now - last_caller_activity
                        if idle >= IDLE_SECONDS:
                            trace('idle_timeout')
                            break
                        if not warned and idle >= IDLE_SECONDS - IDLE_WARNING_SECONDS:
                            warned = True
                            await speak(commentary.say(None, 'The call will end soon due to inactivity. '
                                                       'Speak to stay connected.', now))
                        if pending and (capture is None or not self._speaker_allowed(self.owner)
                                        or not self.receiver.stream_is_current(*capture)):
                            pending.clear()
                        transcript_lengths = (len(self.transcripts['input']), len(self.transcripts['output']))
                        if (transcript_client is not None and transcript_lengths != last_caption_scan
                                and (transcript_post is None or transcript_post.done())
                                and (caption_task is None or caption_task.done())
                                and not delegates and self.pending_turn is None
                                and held_at is None and packet_through >= audible_until
                                and now - max(last_input, last_input_words, last_mic,
                                              last_mouth, last_output_pcm, last_caption_packet) >= 1.0):
                            last_caption_scan = transcript_lengths
                            confirmed = self.captions.eligible(self.transcripts['output'])
                            batch = caption_cursor.take(trace_events, confirmed, quiet=True, skip_unverified=True)
                            if batch:
                                transcript_post = asyncio.create_task(post_exchange(batch))
                        payload = bytes(pending[:len(SILENCE)])
                        del pending[:len(SILENCE)]
                        if not self.current():
                            break
                        await send('session.input_audio.append', audio=base64.b64encode(
                            payload.ljust(len(SILENCE), b'\x00')).decode('ascii'))
                        tick = max(tick + 0.02, loop.time())
                        await asyncio.sleep(max(0, tick - loop.time()))
                    if reader.done():
                        await reader
                    else:
                        closing = True
                        await send('session.close', event_id='close')
                        try:
                            await asyncio.wait_for(close_ack.wait(), timeout=1)
                        except TimeoutError:
                            pass
                    clean = close_ack.is_set()
                finally:
                    reader.cancel()
                    await asyncio.gather(reader, return_exceptions=True)
                    pending_delegates = tuple(delegates)
                    for worker in pending_delegates:
                        worker.cancel()
                    await asyncio.gather(*pending_delegates, return_exceptions=True)
        except Exception as exc:
            log.warning('Discord Azure GPT-Live ended (reason=%s queued_pcm=%d)',
                        str(exc) if isinstance(exc, BridgeFailure) else type(exc).__name__, child.buffered_bytes)
            if not self.ready.is_set():
                raise RuntimeError('Foundry WebSocket did not start') from None
        finally:
            commentary.dispose()
            mixer.stop_speech(child)
            self.receiver.update_capture_grants(frozenset())
            if transcript_post is not None and not transcript_post.done():
                transcript_post.cancel()
                await asyncio.gather(transcript_post, return_exceptions=True)
            submit_caption()
            if caption_task is not None:
                try:
                    await asyncio.wait_for(caption_task, 1.5)
                except TimeoutError:
                    pass
            if trace_events:
                trace('caption_clock', total_chunks=output_chunks, timed_chunks=timed_chunks,
                      local_attempts=caption_attempts, local_decoded=caption_decoded)
                for fragment in self.captions.eligible(self.transcripts['output']):
                    trace('settled_output', fragment=fragment)
                try:
                    await asyncio.to_thread(_save_voice_trace, trace_home, trace_started, trace_events, clean, self.deployment)
                except (OSError, ValueError, TypeError) as exc:
                    log.warning('Could not save Foundry voice trace (%s)', type(exc).__name__)
            log.info('Discord Azure GPT-Live finished: opened=%s clean=%s PCM=%d transcript_fragments=%d/%d',
                     opened is not None, clean, self.received_audio, len(self.transcripts['input']),
                     len(self.transcripts['output']))
