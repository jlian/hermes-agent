"""GPT-Live WebSocket events, parsed once at the socket edge.

Only the documented Azure GPT-Live events are modeled (not Realtime API events):
https://learn.microsoft.com/en-us/azure/foundry/openai/gpt-live-reference
"""
from __future__ import annotations

import base64
import binascii
import json
from dataclasses import dataclass
from typing import Literal

PCM_RATE = 24_000
FRAME_BYTES = 960  # 20 ms of 24 kHz PCM16 mono
# The provider's per-delta size is not documented; refuse anything implausible
# for one streamed chunk rather than decoding it.
MAX_AUDIO_DELTA_BYTES = 2 * PCM_RATE * 2


class ProtocolError(Exception):
    """A malformed provider event; carries a fixed category, never wire text."""


@dataclass(frozen=True, slots=True)
class Started:
    session_id: str | None


@dataclass(frozen=True, slots=True)
class Closed:
    reason: str | None


@dataclass(frozen=True, slots=True)
class OutputAudio:
    pcm: bytes
    start_ms: int | None
    end_ms: int | None


@dataclass(frozen=True, slots=True)
class Transcript:
    side: Literal['input', 'output']
    start_ms: int
    end_ms: int
    text: str

    @property
    def fragment(self) -> tuple[int, int, str]:
        return self.start_ms, self.end_ms, self.text


@dataclass(frozen=True, slots=True)
class DelegationCreated:
    delegation_id: str
    target: str
    offset_ms: int


@dataclass(frozen=True, slots=True)
class ProviderError:
    code: str | None
    client_event_id: str | None


ServerEvent = Started | Closed | OutputAudio | Transcript | DelegationCreated | ProviderError


def _ms(value) -> int | None:
    return value if type(value) is int else None


def _started(event):
    session = event.get('session')
    return Started(session.get('id') if isinstance(session, dict) else None)


def _closed(event):
    reason = event.get('reason')
    return Closed(reason if isinstance(reason, str) else None)


def _audio(event):
    encoded = event.get('delta')
    if not isinstance(encoded, str) or len(encoded) > (MAX_AUDIO_DELTA_BYTES + 2) // 3 * 4:
        raise ProtocolError('invalid_output_chunk')
    try:
        pcm = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error):
        raise ProtocolError('invalid_output_chunk') from None
    if len(pcm) % 2:
        raise ProtocolError('invalid_output_chunk')
    return OutputAudio(pcm, _ms(event.get('start_ms')), _ms(event.get('end_ms')))


def _transcript(side):
    def parse(event):
        start, end, text = _ms(event.get('start_ms')), _ms(event.get('end_ms')), event.get('delta')
        if start is None or end is None or not isinstance(text, str):
            raise ProtocolError('invalid_transcript')
        return Transcript(side, start, end, text)
    return parse


def _delegation(event):
    delegation = event.get('delegation')
    if not isinstance(delegation, dict):
        return None
    ident, target, offset = delegation.get('id'), delegation.get('target'), _ms(event.get('offset_ms'))
    if not isinstance(ident, str) or not ident or not isinstance(target, str) or offset is None:
        return None
    return DelegationCreated(ident, target, offset)


def _error(event):
    error = event.get('error')
    error = error if isinstance(error, dict) else {}
    code, correlated = error.get('code'), error.get('client_event_id')
    return ProviderError(code if isinstance(code, str) else None,
                         correlated if isinstance(correlated, str) else None)


_PARSERS = {
    'session.started': _started,
    'session.closed': _closed,
    'session.output_audio.delta': _audio,
    'session.input_transcript.delta': _transcript('input'),
    'session.output_transcript.delta': _transcript('output'),
    'session.delegation.created': _delegation,
    'error': _error,
    'session.error': _error,
}


def parse(raw: str | bytes) -> ServerEvent | None:
    """One typed event, or None for an event this bridge does not act on."""
    try:
        event = json.loads(raw)
    except ValueError:
        raise ProtocolError('invalid_json') from None
    if not isinstance(event, dict):
        raise ProtocolError('invalid_json')
    parser = _PARSERS.get(event.get('type'))
    return parser(event) if parser is not None else None


def client_event(kind: str, **fields) -> str:
    return json.dumps({'type': kind, **fields})


def audio_append(pcm: bytes) -> str:
    return client_event('session.input_audio.append', audio=base64.b64encode(pcm).decode('ascii'))


def commentary_frames(text: str):
    """Split text for 500-token appends by UTF-8 size, preserving every character."""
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
