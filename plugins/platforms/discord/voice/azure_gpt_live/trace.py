"""A per-session diagnostic trace saved privately under the owning profile."""
from __future__ import annotations

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path


class VoiceTrace:
    def __init__(self, clock, deployment: str):
        self._clock = clock
        self._origin = clock()
        self.started = datetime.now(UTC).isoformat()
        self.deployment = deployment
        self.events: list[dict] = []

    def __call__(self, kind: str, **fields) -> None:
        self.events.append({'type': kind, 'elapsed_ms': round((self._clock() - self._origin) * 1000), **fields})

    def save(self, profile_home: Path, *, clean: bool) -> None:
        directory = profile_home / 'voice-transcripts'
        directory.mkdir(mode=0o700, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix='.foundry-', dir=directory)
        temp = Path(name)
        try:
            with os.fdopen(fd, 'w', encoding='utf-8') as out:
                json.dump({'started': self.started, 'model': self.deployment, 'clean_close': clean,
                           'events': self.events}, out, ensure_ascii=False)
            temp.replace(temp.with_name(temp.name[1:] + '.json'))
        finally:
            temp.unlink(missing_ok=True)


def trace_home(adapter) -> Path:
    from hermes_constants import get_hermes_home

    if profile := getattr(adapter, '_owner_profile', None):
        from hermes_cli.profiles import get_profile_dir

        return Path(get_profile_dir(profile))
    return Path(get_hermes_home())
