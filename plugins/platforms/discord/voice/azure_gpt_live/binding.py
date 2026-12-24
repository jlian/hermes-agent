"""Bind each client delegation to the caller's own words, once.

``session.delegation.created`` carries an ID, a target and ``offset_ms`` on the
provider timeline, never the request text. The caller's input transcript can
still be arriving, so each delegation waits for a short, bounded settle window,
then binds the utterance that ends at its offset. Fragments are consumed when
bound, so overlapping delegations never share words. Both sides of the
conversation before the request travel with it as context, so a handoff after
"yes" to GPT-Live's own suggestion still makes sense to Hermes.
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


@dataclass
class TranscriptLedger:
    """Timed provider transcripts for one provider session only."""

    input: list[Fragment] = field(default_factory=list)
    output: list[Fragment] = field(default_factory=list)
    _consumed_through: int = -1
    _seen: set[str] = field(default_factory=set)
    last_input_at: float = float('-inf')

    def add(self, side: str, fragment: Fragment, *, now: float) -> None:
        getattr(self, side).append(fragment)
        if side == 'input':
            self.last_input_at = now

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

    def bind(self, delegation_id: str, offset_ms: int) -> BoundRequest:
        fragments = [part for part in self.input if part[1] > self._consumed_through]
        selected = delegation_fragments(fragments, offset_ms)
        text = delegation_request(fragments, offset_ms)
        if text:
            self._consumed_through = max(
                [self._consumed_through, *(end for _, end, _ in fragments if end <= offset_ms + _OFFSET_SLACK_MS)])
        return BoundRequest(delegation_id, text, selected[0][0] if selected else None)

    def conversation_before(self, before_ms: int, *, limit: int = 64) -> list[tuple[str, str]]:
        """Both sides' turns that ended before ``before_ms``, oldest first, as (side, text)."""
        rows = sorted([(*part, 'input') for part in self.input if part[1] <= before_ms]
                      + [(*part, 'output') for part in self.output if part[1] <= before_ms])[-limit:]
        turns: list[tuple[str, str]] = []
        last_end = None
        for start, end, text, side in rows:
            if turns and turns[-1][0] == side:
                joined = turns[-1][1]
                # Deltas of one utterance abut in time; a gap means a new utterance.
                if start > last_end and joined[-1:].strip() and text[:1].strip():
                    joined += ' '
                turns[-1] = (side, joined + text)
            else:
                turns.append((side, text))
            last_end = end
        return [(side, text.strip()) for side, text in turns if text.strip()]
