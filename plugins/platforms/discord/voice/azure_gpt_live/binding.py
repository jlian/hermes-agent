"""Bind each client delegation to the caller's own words, once.

``session.delegation.created`` carries an ID, a target and ``offset_ms`` on the
provider timeline, never the request text. The caller's input transcript can
still be arriving, so each delegation waits for a short, bounded settle window,
then binds the utterance that ends at its offset. Fragments are consumed when
bound, so overlapping delegations never share words. The bound request freezes
the parent turn that was live when the words were heard.
"""
from __future__ import annotations

from dataclasses import dataclass, field

SETTLE_MIN_SECONDS = 0.3
SETTLE_QUIET_SECONDS = 0.65
SETTLE_MAX_SECONDS = 4.0
# The provider may open the delegation slightly before the last fragment ends.
_OFFSET_SLACK_MS = 250
_FIRST_GAP_MS = 8_000  # Its own acknowledgment can precede the delegation.
_WORD_GAP_MS = 900
_MAX_UTTERANCE_MS = 30_000

Fragment = tuple[int, int, str]


def delegation_fragments(fragments, offset_ms) -> list[Fragment]:
    """The latest caller utterance at or just before ``offset_ms``, not the reply."""
    tail = []
    edge = offset_ms
    for start, end, text in reversed(sorted(fragments, key=lambda part: part[:2])):
        if end > offset_ms + _OFFSET_SLACK_MS:
            continue
        if edge - end > (_WORD_GAP_MS if tail else _FIRST_GAP_MS) or offset_ms - start > _MAX_UTTERANCE_MS:
            break
        tail.append((start, end, text))
        edge = start
    return list(reversed(tail))


def delegation_request(fragments, offset_ms) -> str:
    return ''.join(part[2] for part in delegation_fragments(fragments, offset_ms)).strip()


@dataclass(frozen=True, slots=True)
class BoundRequest:
    delegation_id: str
    text: str
    first_start_ms: int | None
    parent: object  # The Hermes turn that was live when these words were spoken.


@dataclass
class TranscriptLedger:
    """Timed provider transcripts for one provider session only."""

    input: list[Fragment] = field(default_factory=list)
    output: list[Fragment] = field(default_factory=list)
    _parents: dict[Fragment, object] = field(default_factory=dict)
    _consumed_through: int = -1
    _seen: set[str] = field(default_factory=set)
    last_input_at: float = float('-inf')

    def add(self, side: str, fragment: Fragment, *, now: float, parent: object) -> None:
        getattr(self, side).append(fragment)
        if side == 'input':
            self.last_input_at = now
            if parent is not None:
                self._parents[fragment] = parent

    def claim(self, delegation_id: str) -> bool:
        """True once per delegation ID; providers may repeat events."""
        if delegation_id in self._seen:
            return False
        self._seen.add(delegation_id)
        return True

    def settled(self, now: float, opened_at: float) -> bool:
        if now - opened_at < SETTLE_MIN_SECONDS:
            return False
        return now - opened_at >= SETTLE_MAX_SECONDS or now - self.last_input_at >= SETTLE_QUIET_SECONDS

    def bind(self, delegation_id: str, offset_ms: int, *, parent_at_event: object) -> BoundRequest:
        fragments = [part for part in self.input if part[1] > self._consumed_through]
        selected = delegation_fragments(fragments, offset_ms)
        text = delegation_request(fragments, offset_ms)
        parent = next((self._parents[part] for part in reversed(selected) if part in self._parents),
                      parent_at_event)
        if text:
            self._consumed_through = max(
                [self._consumed_through, *(end for _, end, _ in fragments if end <= offset_ms + _OFFSET_SLACK_MS)])
        return BoundRequest(delegation_id, text, selected[0][0] if selected else None, parent)

    def context_before(self, before_ms: int, *, limit: int = 32) -> list[Fragment]:
        """Caller fragments that ended before ``before_ms`` and belong to no Hermes turn."""
        rows = [part for part in self.input if part[1] <= before_ms and part not in self._parents]
        return sorted(rows)[-limit:]
