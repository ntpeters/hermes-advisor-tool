"""Who may consult the advisor, and how often."""

from __future__ import annotations

import threading
import time

from . import config, history

_lock = threading.Lock()
_usage: dict[str, list[float]] = {}
_HOUR = 3600.0


def bucket(sender: str) -> str:
    """Rate-limit key: the sender, or one shared bucket for local sessions, which have none."""
    return sender or "local"


def used_this_hour(sender: str) -> int:
    now = time.time()
    with _lock:
        return sum(1 for t in _usage.get(bucket(sender), []) if now - t < _HOUR)


def permit(session_id: str | None, s: config.Settings) -> str | None:
    """None if this session's sender may consult now, else the reason. Local CLI/desktop
    sessions carry no sender id and are always the operator."""
    sender = history.sender(session_id)
    with _lock:
        if sender and s.allowed_users and sender not in s.allowed_users:
            return "advisor is restricted to allowed users"
        cap = s.max_per_hour
        if cap > 0:
            key = bucket(sender)
            now = time.time()
            hits = [t for t in _usage.get(key, []) if now - t < _HOUR]
            if len(hits) >= cap:
                _usage[key] = hits
                return f"advisor hourly limit reached ({cap}/h)"
            hits.append(now)
            _usage[key] = hits
    return None
