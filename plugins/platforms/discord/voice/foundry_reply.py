"""Read successive settled sentences of an already-visible Discord reply."""

import re

_SENTENCE_END = re.compile(r'[!?](?=\s+\S)|(?<!\b[A-Z])[.](?=\s+[A-Z])')
_PLAIN = re.compile(r"[\w\s.,!?;:'’()\-]+\Z")


class ReplySpeechStream:
    def __init__(self):
        self.reset()

    def reset(self):
        self.prefix = ''

    def remaining(self, text):
        if self.prefix and (text == self.prefix or text.startswith(self.prefix + ' ')):
            return text[len(self.prefix):].lstrip()
        return text

    def snapshot(self, text):
        if not text or len(text) > 800 or not _PLAIN.fullmatch(text):
            return ''
        text = ' '.join(text.split())
        if self.prefix and not text.startswith(self.prefix + ' '):
            return ''
        from .spoken_turn import _might_split_registered_value, scrub_spoken_text

        text = scrub_spoken_text(text, through=len(text))
        if not text or (self.prefix and not text.startswith(self.prefix + ' ')):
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
