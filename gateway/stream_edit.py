"""Pacing shared by mutable reply previews and live captions."""


def edit_due(elapsed, size, interval, threshold, *, backing_off=False):
    return bool(size and (elapsed >= interval or (not backing_off and size >= threshold)))


def edit_backoff(interval, retry_after=None):
    backoff = min(interval * 2, 10.0)
    if isinstance(retry_after, (int, float)) and retry_after > 0:
        backoff = max(backoff, min(float(retry_after), 30.0))
    return backoff