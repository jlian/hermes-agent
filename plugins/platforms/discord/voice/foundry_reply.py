"""Read successive settled sentences of an already-visible Discord reply."""

import logging
import re

from agent.redaction.exact_stream import ExactValueStreamScrubber
from gateway.stream_consumer_redact import redact_to_fixpoint, settled_end
from speech.synthesis.text_normalize import prepare_spoken_text

logger = logging.getLogger(__name__)

_SENTENCE_END = re.compile(r'[!?](?=\s+\S)|(?<!\b[A-Z])[.](?=\s+[A-Z])')
_PLAIN = re.compile(r"[\w\s.,!?;:'’()\-]+\Z")


def scrub_spoken_text(text: str, *, through: int | None = None) -> str | None:
    """Use the forced chat-egress policy; do not commit an unsettled boundary."""
    try:
        if through is not None and settled_end(text) < through:
            return None
        return redact_to_fixpoint(text)
    except Exception:
        logger.debug("Discord speech egress scrub failed")
        return None


def _might_split_registered_value(text: str) -> bool:
    """A registered literal may use spaces and punctuation, unlike token-shaped keys."""
    for view in {text, " ".join(prepare_spoken_text(text, max_chars=None).split())}:
        scrubber = ExactValueStreamScrubber()
        scrubber.feed(view)
        if scrubber.held_back():
            return True
    return False


class ReplySpeechStream:
    def __init__(self):
        self.reset()

    def reset(self):
        self.prefix = ''

    def remaining(self, text):
        if self.prefix and text.startswith(self.prefix):
            return text[len(self.prefix):]
        return text

    def snapshot(self, text):
        if not text or len(text) > 800 or not _PLAIN.fullmatch(text):
            return ''
        if self.prefix and not text.startswith(self.prefix):
            return ''
        text = scrub_spoken_text(text, through=len(text))
        if not text or (self.prefix and not text.startswith(self.prefix)):
            return ''
        ends = list(_SENTENCE_END.finditer(text))
        if not ends:
            return ''
        ready = text[:ends[-1].end()]
        if len(ready) <= len(self.prefix) or _might_split_registered_value(ready):
            return ''
        delta = self.remaining(ready)
        self.prefix = ready
        return delta
