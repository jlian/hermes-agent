"""Bounded, best-effort narration sharing the classic Discord reply's fenced player."""

import asyncio
import logging
import re
import threading

from agent.redaction.exact_stream import ExactValueStreamScrubber
from gateway.response_filters import is_intentional_silence_response, strip_trailing_silence_marker
from gateway.stream_consumer_redact import redact_to_fixpoint, settled_end
from speech.synthesis.delivery import _split_text_for_tts
from speech.synthesis.text_normalize import PreparedSpeechText, prepare_spoken_text

logger = logging.getLogger(__name__)

# An opening sentence is opportunistic, not a provider commitment. Avoid
# rendering incomplete markup, code, structured payloads or transport markers.
_SENTENCE = re.compile(r"^(.{12,239}?[.!?])(?=\s)", re.DOTALL)
_SENTENCE_END = re.compile(r"[.!?](?=\s)")
_MARKUP = re.compile(r"[<>{}\[\]`|｜]|\bMEDIA:|(?:^|\n)\s*(?:data:|event:|id:)", re.I)
_PLAIN_OPENING = re.compile(r"[A-Za-z0-9 .!?,'’\-]+\Z")
_MAX_TEXT = 2000
_MAX_PARTS = 8


def _remove_prefix(text: str, prefix: str) -> str | None:
    if not prefix:
        return text
    if text == prefix:
        return ""
    if text.startswith(prefix) and text[len(prefix)].isspace():
        return text[len(prefix):].lstrip()
    return None


def scrub_spoken_text(text: str, *, through: int | None = None) -> str | None:
    """Use the forced chat-egress policy; do not commit an unsettled boundary."""
    try:
        if through is not None and settled_end(text) < through:
            return None
        return redact_to_fixpoint(text)
    except Exception:
        logger.debug("Discord speech egress scrub failed")
        return None


def speech_payload(text: str) -> PreparedSpeechText | None:
    """Check both raw and normalized text; callers must not normalize the result again."""
    try:
        raw = redact_to_fixpoint(text)
        # The provider splitter collapses whitespace. Apply the same transform
        # to the whole script *before* checking literals that could straddle it.
        payload = redact_to_fixpoint(" ".join(prepare_spoken_text(raw, max_chars=None).split()))
        return PreparedSpeechText(payload) if payload else None
    except Exception:
        logger.debug("Discord speech preparation failed")
        return None


def _might_split_registered_value(text: str) -> bool:
    """A registered literal may use spaces and punctuation, unlike token-shaped keys."""
    for view in {text, " ".join(prepare_spoken_text(text, max_chars=None).split())}:
        scrubber = ExactValueStreamScrubber()
        scrubber.feed(view)
        if scrubber.held_back():
            return True
    return False


def _strip_commentary_overlap(text: str, spoken: str) -> str:
    """Drop an exact repeat at the start, including a complete sentence from a longer update."""
    remainder = _remove_prefix(text, spoken)
    if remainder is not None:
        return remainder
    # Do not cut an unfinished phrase or drop sentences from the middle of the answer.
    for end in reversed([m.end() for m in _SENTENCE_END.finditer(spoken)]):
        remainder = _remove_prefix(text, spoken[:end])
        if remainder is not None:
            return remainder
    return text


class SpokenTurn:
    """One loop-owned producer; callbacks only post visible text onto that loop."""

    def __init__(self, adapter, guild_id, event, current, child):
        self.adapter, self.guild_id, self.event = adapter, guild_id, event
        self.current, self.child = current, child
        self.loop = asyncio.get_running_loop()
        self.parts = asyncio.Queue(maxsize=_MAX_PARTS + 1)  # one slot for EOS
        self.count = 0
        self.task = None
        self.tail = ""
        self.closed = False
        self.stream_failed = False
        self.attempt = None
        self.child.packet_lock = self._packet_lock = threading.Lock()
        self.delta = ""
        self.prefix = ""
        self.interim = None
        self.prior = []
        self._past_tool_boundary = False
        self._received_commentary = False

    def on_delta(self, text, *, attempt=None):
        self.loop.call_soon_threadsafe(self._accept_delta, text, attempt)

    def on_commentary(self, text):
        self.loop.call_soon_threadsafe(self._accept_commentary, text)

    def on_stream_failure(self):
        # Revoke already-read PCM as well as future pieces. A retry may change
        # the whole response; after this point only a silent attempt can fall back.
        with self._packet_lock:
            self.stream_failed = True

    def _attempt_current(self):
        return not self.stream_failed and (self.attempt is None or self.attempt())

    def _accept_delta(self, text, attempt):
        if self.closed or self.stream_failed:
            return
        if text is None:
            self._past_tool_boundary = True
            if completed := self.interim or self.prefix:
                if len(self.prior) < _MAX_PARTS:
                    self.prior.append(completed)
            self.delta, self.prefix, self.interim = "", "", None
            return
        if attempt is not None:
            if self.attempt is None:
                self.attempt = attempt
            if self.attempt is not attempt or not attempt():
                return
        # Once a tool round spoke, the next response might repeat any prefix
        # of that commentary. Keep later deltas text-only; completed hooks and
        # the committed answer have enough context to reconcile the overlap.
        if self._past_tool_boundary or self.prior or self.prefix or self.interim is not None or self.delta is None:
            return
        if len(self.delta) + len(text) > _MAX_TEXT:
            self.delta = None
            return
        self.delta += text
        context = self.delta.lstrip()
        match = _SENTENCE.match(context)
        if match:
            if self._offer(match[1], observed=context):
                self.prefix = match[1]
            self.delta = None  # never repeatedly retry a rejected speculative opening

    def _accept_commentary(self, text):
        if self.closed or self.stream_failed or not text.strip():
            return
        text = text.strip()
        # Stock chat-completions reports the same round here just before the
        # tool boundary. Don't replay a prefix we already offered to playout.
        remainder = _remove_prefix(text, self.prefix)
        if remainder is None:
            return  # revised or incomparable text; keep the written commentary authoritative
        if self.interim == text:
            return
        if not remainder or self._offer(remainder, observed=text, skip=self.prefix):
            self.interim = text

    def on_delivered_commentary(self, text):
        """Called on the owning loop, after this voice turn's Discord send succeeds."""
        attempt_current = self._attempt_current()
        current = self.current()
        if self.closed or not attempt_current or not current:
            logger.info("Discord voice commentary declined: closed=%s attempt=%s call=%s",
                        self.closed, attempt_current, current)
            return
        text = text.strip()
        if not text or is_intentional_silence_response(text):
            return
        safe = speech_payload(text)
        if not safe:
            return
        if not self._received_commentary:
            # Only the first segment can have an early opening. The tool boundary
            # can move it to prior before Discord's HTTP send finishes.
            opening = self.prefix or (self.prior[0] if self.prior else "")
            spoken = speech_payload(opening) if opening else None
            if spoken:
                remainder = _remove_prefix(safe, spoken)
                if remainder is not None:
                    safe = remainder
                    if self.prefix:
                        self.prior.append(self.prefix)
                        self.prefix = ""
        self._received_commentary = True
        self._past_tool_boundary = True
        count_before = self.count
        for part in _split_text_for_tts(safe, _MAX_TEXT):
            if not self._queue_part(PreparedSpeechText(part)):
                break
            self.prior.append(part)
        logger.info("Discord voice commentary queued: parts=%d", self.count - count_before)

    def _offer(self, text, *, observed=None, skip=""):
        if (not text or len(text) > _MAX_TEXT or self.count >= _MAX_PARTS
                or _MARKUP.search(text)
                or is_intentional_silence_response(text)):
            return False
        # Do not feed a cut into the scrubber without its original context. In
        # particular, labels and their values can straddle a sentence boundary.
        candidate = observed if skip and observed is not None else text
        if observed is not None and not skip and observed != candidate:
            # No speculative cut through formatting or a registered literal.
            # A raw delimiter alone is not evidence of a normalized separator.
            if (not _PLAIN_OPENING.fullmatch(candidate) or not _PLAIN_OPENING.fullmatch(observed)
                    or _might_split_registered_value(candidate)):
                return False
        safe = scrub_spoken_text(candidate, through=len(candidate))
        if safe is None:
            return False
        if observed is not None and observed != candidate:
            full = scrub_spoken_text(observed, through=len(candidate))
            if full is None or _remove_prefix(full.rstrip(), safe) is None:
                return False
        if skip:
            prefix = scrub_spoken_text(skip)
            safe = _remove_prefix(safe, prefix) if prefix else None
        spoken = speech_payload(safe) if safe else None
        return self._queue_part(spoken)

    def _queue_part(self, spoken):
        if (not spoken or self.count >= _MAX_PARTS
                or not self._attempt_current() or not self.current()):
            return False
        self.count += 1
        self.parts.put_nowait(spoken)
        if self.task is None:
            self.task = asyncio.create_task(self._play())
        return True

    async def _segments(self):
        while (part := await self.parts.get()) is not None:
            yield part
        for part in _split_text_for_tts(self.tail, _MAX_TEXT):
            yield PreparedSpeechText(part)

    async def _play(self):
        try:
            played, error = await self.adapter._play_committed_segments(
                self.guild_id, self.event.source, self._segments(),
                lambda: not self.closed and self._attempt_current() and self.current(), child=self.child,
            )
            logger.info("Discord voice speech ended: played=%s error=%s", played, bool(error))
            if error and self.child.played and self.current():
                logger.debug("Discord spoken turn stopped: %s", error)
        except Exception as exc:
            logger.info("Discord voice speech error: type=%s", type(exc).__name__)
            logger.debug("Discord spoken turn failed", exc_info=True)

    async def finish(self, result):
        final = result.get("final_response") if isinstance(result, dict) else None
        if (not isinstance(final, str) or not final.strip() or final.strip() == "(empty)"
                or is_intentional_silence_response(final) or result.get("failed")
                or result.get("interrupted") or result.get("completed") is False):
            # Never synthesize a failure diagnostic or replay an abandoned prefix.
            self.event._spoken_turn_handled = True
            await self.close()
            return
        if self.stream_failed or not self.current():
            await self.close()
            return
        if self.task is None:
            return  # no early segments: preserve the established final-voice path
        if not self.task.done():
            remainder = speech_payload(strip_trailing_silence_marker(final).strip()) or ""
            # Some providers repeat commentary as the final (or prefix it with
            # prior commentary). Consume only an ordered match, not a global set.
            for prefix in self.prior:
                safe_prefix = speech_payload(prefix)
                if safe_prefix:
                    remainder = _strip_commentary_overlap(remainder, safe_prefix)
            if self.interim:
                interim = speech_payload(self.interim)
                trimmed = _strip_commentary_overlap(remainder, interim) if interim else None
                # An unmatched, already spoken speculative opening is not a
                # reliable cursor into a revised canonical response.
                remainder = None if self.prefix and trimmed == remainder else trimmed
            elif self.prefix:
                prefix = speech_payload(self.prefix)
                remainder = _remove_prefix(remainder, prefix) if prefix else None
            self.tail = remainder or ""
            self.parts.put_nowait(None)
            await self.task
        await self.close()

    async def close(self):
        self.closed = True
        if self.task is not None and not self.task.done():
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
        if self.child.played or not self.current():
            # A packet handoff forbids whole-reply replay; revoked call/turn
            # ownership also forbids re-acquiring a fresh fence for this reply.
            self.event._spoken_turn_handled = True
