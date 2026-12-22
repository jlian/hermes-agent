"""Explicit answers to the exact native prompt delivered in this call."""

from collections.abc import Callable
from dataclasses import dataclass
import re
from secrets import choice

_WORDS = ('maple', 'copper', 'river', 'lemon', 'island', 'silver', 'forest', 'pebble',
          'orange', 'blue', 'candle', 'garden', 'melon', 'cloud', 'ocean', 'paper')
_CARD_REPLY = re.compile(
    r'(?:approve once|deny)(?:[, ]|$)|answer(?:[, ]+(?:' + '|'.join(_WORDS) + r')){3}\b',
    re.IGNORECASE,
)


def is_spoken_card_reply(text: str) -> bool:
    """Keep stale card phrases out of normal turn dispatch without reserving ordinary 'answer …'."""
    return bool(_CARD_REPLY.match(text.strip()))


def spoken_code(length=3):
    return ' '.join(choice(_WORDS) for _ in range(length))


@dataclass
class SpokenApproval:
    code: str
    resolve: Callable[[str], bool]
    is_pending: Callable[[], bool] = lambda: True
    used: bool = False

    def answer(self, text: str) -> bool:
        code = r'[, ]+'.join(map(re.escape, self.code.split()))
        match = re.fullmatch(r'(approve once|deny)[, ]+' + code + r'[.!?]?', text.strip(), re.IGNORECASE)
        if self.used or match is None or not self.is_pending():
            return False
        self.used = self.resolve('once' if match[1].casefold() == 'approve once' else 'deny')
        return self.used


@dataclass
class SpokenClarify:
    code: str
    resolve: Callable[[str], bool]
    is_pending: Callable[[], bool] = lambda: True
    used: bool = False

    def answer(self, text: str) -> bool:
        code = r'[, ]+'.join(map(re.escape, self.code.split()))
        match = re.fullmatch(r'answer[, ]+' + code + r'[:,.]?\s+(.+)', text.strip(), re.IGNORECASE)
        if self.used or match is None or not self.is_pending() or not self.resolve(match[1].strip()):
            return False
        self.used = True
        return True
