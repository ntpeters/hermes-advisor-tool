"""Who may consult the advisor, and how often.

``max_per_turn`` counts tool and ``auto`` calls; ``max_per_hour`` counts every call per
sender; ``max_per_session`` counts every call in the session but stops only ``auto`` calls
(a soft stop: the tool and the command keep working within the other caps). Local CLI and
Desktop sessions carry no sender id: they share one operator bucket and pass the allow list.
"""

from __future__ import annotations

import threading
import time
from typing import Literal

from . import config, history

Path = Literal["tool", "command", "auto"]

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


def user_allowed(sender: str, s: config.Settings) -> bool:
    return not sender or not s.allowed_users or sender in s.allowed_users


def gate_platform_allowed(platform: str, s: config.Settings) -> bool:
    return not s.platforms or (platform or "").lower() in s.platforms


def permit(session_id: str | None, s: config.Settings, *, path: Path = "tool", sender: str | None = None) -> str | None:
    """None, after counting the call against every cap, if it may go ahead; else the reason,
    with nothing counted. ``sender`` overrides the one recorded for the session."""
    who = history.sender(session_id) if sender is None else sender
    if not user_allowed(who, s):
        return "advisor is restricted to allowed users"
    with _lock:
        key = bucket(who)
        now = time.time()
        hits = [t for t in _usage.get(key, []) if now - t < _HOUR]
        _usage[key] = hits
        if s.max_per_hour and len(hits) >= s.max_per_hour:
            return f"advisor hourly limit reached ({s.max_per_hour} per hour)"
        refused = history.try_spend(session_id, turn_cap=None if path == "command" else s.max_per_turn,
                                    session_cap=s.max_per_session if path == "auto" else 0)
        if refused:
            return refused
        hits.append(now)
    return None
