"""``CallCapture``: which speakers the shared receiver may buffer for one Discord call.

Grants are published to the receiver from the event loop; the UDP thread only reads them, so a
revoked or re-generated call never lets its PCM reach the provider.
"""
from __future__ import annotations

from ..receiver import ChainedPCM, VoiceReceiver


class CallCapture:
    def __init__(self, adapter, guild_id: int, receiver: VoiceReceiver):
        self.adapter, self.guild_id, self.receiver = adapter, guild_id, receiver
        self.capture_generation = None
        self.gate_version = getattr(adapter, '_live_gate_version', None)

    def _capture_generation(self):
        if (self.adapter._voice_receivers.get(self.guild_id) is self.receiver
                and self.adapter.voice_realtime_session(self.guild_id) is None):
            return self.adapter.voice_call_generation(self.guild_id)
        return None

    def _speaker_allowed(self, user_id: int) -> bool:
        try:
            return self.adapter._chained_voice_speaker_allowed(self.guild_id, user_id) is True
        except Exception:
            return False  # An unavailable policy is not a grant.
        finally:
            version = getattr(self.adapter, '_live_gate_version', None)
            if version != self.gate_version:
                self.gate_version = version
                self.receiver.update_capture_grants(frozenset())

    def _capture_allowed(self, user_id: int) -> bool:
        generation = self._capture_generation()
        if generation is None or generation != self.capture_generation:
            self.receiver.update_capture_grants(frozenset())
            return False
        if self._speaker_allowed(user_id):
            return True
        self.receiver.revoke_capture_grant(user_id)
        return False

    def enable_capture(self) -> None:
        if not self.receiver.chained_input:
            self.receiver.set_chained_capture(True)
            self._refresh_grants()

    def _refresh_grants(self) -> None:
        generation = self._capture_generation()
        if generation != self.capture_generation:
            self.receiver.update_capture_grants(frozenset())
            self.capture_generation = generation
        grants = frozenset()
        if generation is not None:
            channel = self.adapter._voice_clients[self.guild_id].channel
            grants = frozenset(uid for uid in getattr(channel, 'voice_states', {})
                               if self._speaker_allowed(uid))
        self.receiver.update_capture_grants(grants)

    def _current(self, binding, frame: ChainedPCM) -> bool:
        generation, epoch, pause = binding
        return (generation is not None and generation == self.capture_generation
                and self._capture_allowed(frame.user_id)
                and self.receiver.stream_is_current(epoch, pause, frame.ssrc, frame.user_id))
