"""Discord ↔ Azure GPT-Live bridge for one authorized caller.

Modules:
- ``config``: provider instructions, endpoint/deployment, API key, the private caller.
- ``history``: the bounded, permission-checked Discord text that seeds a session.
- ``wire``: documented GPT-Live events parsed into frozen dataclasses; client event builders.
- ``playout``: non-blocking, in-order handoff of provider PCM to the Discord mixer thread.
- ``mic``: the paced caller audio sender (drop-oldest past its bound).
- ``binding``: timed transcripts and binding each delegation to the caller's words once.
- ``handoff``: routing a bound delegation to a native card, a follow-up, or a new Hermes turn.
- ``idle``: call inactivity and delegated-work limits.
- ``trace``: the private per-session diagnostic trace.
- ``stall``: records what held the event loop or interpreter while speech was due.
- ``capture``: the per-call speaker grants the shared receiver may buffer.
- ``session``: one provider WebSocket session and how it ended.
- ``bridge``: ``FoundryInput``, the gateway/adapter contract and recovery across sessions.
"""
from .binding import delegation_request
from .bridge import FoundryInput
from .config import INSTRUCTIONS, KEY, azure_connection, load_key, private_owner
from .history import seed_visible_history, voice_history_readable
from .idle import VoiceIdleTimer
from .mic import next_mic_tick, to_foundry

__all__ = [
    'INSTRUCTIONS', 'KEY', 'FoundryInput', 'VoiceIdleTimer', 'azure_connection', 'delegation_request',
    'load_key', 'next_mic_tick', 'private_owner', 'seed_visible_history', 'to_foundry',
    'voice_history_readable',
]
