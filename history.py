"""Per-session store: the conversation history captured at pre_llm_call, LRU-evicted."""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Dict, List, Optional

_lock = threading.Lock()
_history: "OrderedDict[str, List[Any]]" = OrderedDict()
_MAX_SESSIONS = 64
_senders: Dict[str, str] = {}
_models: Dict[str, str] = {}


def remember(session_id: str, messages: List[Any], sender_id: str = "", model: str = "") -> None:
    if not session_id:
        return
    with _lock:
        if sender_id:
            _senders[session_id] = str(sender_id)
        if model:
            _models[session_id] = str(model)
        _history[session_id] = messages
        _history.move_to_end(session_id)
        while len(_history) > _MAX_SESSIONS:
            _history.popitem(last=False)


def recall(session_id: Optional[str]) -> List[Any]:
    """This session's history; empty for an unknown session, never another session's."""
    with _lock:
        return list(_history.get(session_id or "", []))


def sender(session_id: Optional[str]) -> str:
    with _lock:
        return _senders.get(session_id or "", "")


def model(session_id: Optional[str]) -> str:
    """The executor model this session last ran on ("" before its first turn)."""
    with _lock:
        return _models.get(session_id or "", "")


def text(content: Any) -> str:
    """Plain text of a message's content; images become [image]."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") in ("text", "input_text", "output_text"):
                    parts.append(str(block.get("text", "")))
                elif block.get("type") in ("image", "image_url", "input_image"):
                    parts.append("[image]")
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(p for p in parts if p)
    return "" if content is None else str(content)
