"""Who may consult the advisor, and how often."""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional

from . import history

_lock = threading.Lock()
_usage: Dict[str, List[float]] = {}


def permit(session_id: Optional[str], s: Dict[str, Any]) -> Optional[str]:
    """None if this session's sender may consult now, else the reason. Local CLI/desktop
    sessions carry no sender id and are always the operator."""
    sender = history.sender(session_id)
    with _lock:
        allowed = [str(u) for u in (s.get("allowed_users") or [])]
        if sender and allowed and sender not in allowed:
            return "advisor is restricted to allowed users"
        cap = int(s.get("max_per_hour") or 0)
        if cap > 0:
            key = sender or "local"
            now = time.time()
            hits = [t for t in _usage.get(key, []) if now - t < 3600]
            if len(hits) >= cap:
                _usage[key] = hits
                return f"advisor hourly limit reached ({cap}/h)"
            hits.append(now)
            _usage[key] = hits
    return None
