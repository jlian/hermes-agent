"""Call inactivity policy: warn, then end an idle call; cap delegated work separately."""
from __future__ import annotations

from enum import StrEnum

IDLE_SECONDS = 120.0
IDLE_WARNING_SECONDS = 15.0
DELEGATED_VOICE_LIMIT_SECONDS = 600.0


class IdleAction(StrEnum):
    WARN = 'warn'
    IDLE_TIMEOUT = 'idle_timeout'
    WORK_TIMEOUT = 'work_timeout'


class VoiceIdleTimer:
    def __init__(self, now, *, idle_seconds, warning_seconds, work_seconds):
        self.idle_seconds = idle_seconds
        self.warning_seconds = warning_seconds
        self.work_seconds = work_seconds
        self.last_activity = now
        self.busy_since = None
        self.warning_current = False

    def caller_activity(self, now):
        self.last_activity = now
        self.warning_current = False

    def check(self, now, *, busy=False) -> IdleAction | None:
        if busy:
            if self.busy_since is None:
                self.busy_since = now
            self.warning_current = False
            if now - self.busy_since >= self.work_seconds:
                return IdleAction.WORK_TIMEOUT
            return None
        if self.busy_since is not None:
            self.busy_since = None
            self.caller_activity(now)
        idle = now - self.last_activity
        if idle >= self.idle_seconds:
            return IdleAction.IDLE_TIMEOUT
        if not self.warning_current and idle >= self.idle_seconds - self.warning_seconds:
            self.warning_current = True
            return IdleAction.WARN
        return None
