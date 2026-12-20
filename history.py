"""Per-session store: the history snapshot, this turn's tool ledger, and past advice.

Everything is in memory, keyed by session id, with the least recently used session
evicted past ``MAX_SESSIONS``. Hermes takes the snapshot at ``pre_llm_call``, once per
user turn, so the tool calls made during the turn arrive through ``post_tool_call`` into
the ledger; ``post_llm_call`` folds them back in with the finished turn's history.
"""

from __future__ import annotations

import copy
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

MAX_SESSIONS = 64
MAX_LEDGER = 200          # tool calls kept per turn; older ones are counted, not kept
RESULT_KEEP = 8000        # characters of each tool result kept (head and tail)
ADVISOR_TOOL = "advisor"  # the plugin's own tool: its results are kept as advice, not in the ledger


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: Any
    result: str
    ok: bool
    error: str = ""
    duration_ms: int = 0


@dataclass(frozen=True)
class Advice:
    turn: int
    question: str
    text: str


@dataclass
class Session:
    messages: list[Any] = field(default_factory=list)
    sender: str = ""
    platform: str = ""
    model: str = ""
    turn: int = 0                 # user turns seen; the current turn's number
    turn_id: str = ""
    ledger: list[ToolCall] = field(default_factory=list)
    ledger_dropped: int = 0
    turn_complete: bool = False   # post_llm_call folded the ledger into messages
    turn_calls: int = 0           # advisor calls this turn (tool and auto)
    session_calls: int = 0
    advice: list[Advice] = field(default_factory=list)


_lock = threading.Lock()
_sessions: OrderedDict[str, Session] = OrderedDict()


def _session(session_id: str) -> Session:
    """The session's entry, created and marked most recently used. Caller holds the lock."""
    entry = _sessions.get(session_id)
    if entry is None:
        entry = _sessions[session_id] = Session()
    _sessions.move_to_end(session_id)
    while len(_sessions) > MAX_SESSIONS:
        _sessions.popitem(last=False)
    return entry


def clip_middle(text: str, keep: int) -> str:
    if len(text) <= keep:
        return text
    head = keep * 5 // 8
    tail = keep - head
    return f"{text[:head]}\n[... {len(text) - keep:,} chars omitted]\n{text[-tail:]}"


def begin_turn(session_id: str, messages: list[Any], *, sender: str = "",  # noqa: PLR0913 - the hook's fields
               platform: str = "", model: str = "", turn_id: str = "") -> None:
    """A new user turn: store its history, reset the ledger and the per-turn count."""
    if not session_id:
        return
    with _lock:
        s = _session(session_id)
        s.messages = list(messages)
        s.sender = str(sender or s.sender)
        s.platform = str(platform or s.platform)
        s.model = str(model or s.model)
        # The turn's number is its user message's ordinal, as the brief numbers turns, so a
        # resumed session's advice lines up with its history.
        s.turn = max(sum(1 for m in s.messages if isinstance(m, dict) and m.get("role") == "user"), s.turn + 1)
        s.turn_id = str(turn_id or "")
        s.ledger = []
        s.ledger_dropped = 0
        s.turn_complete = False
        s.turn_calls = 0


def end_turn(session_id: str, messages: list[Any]) -> None:
    """The turn finished: its full history replaces the snapshot and absorbs the ledger."""
    if not session_id or not messages:
        return
    with _lock:
        s = _session(session_id)
        s.messages = list(messages)
        s.ledger = []
        s.ledger_dropped = 0
        s.turn_complete = True


def record_tool(session_id: str, call: ToolCall, turn_id: str = "") -> None:
    if not session_id:
        return
    with _lock:
        s = _session(session_id)
        if turn_id and turn_id != s.turn_id:
            # A new turn without a pre_llm_call: Hermes skipped or suppressed it, or never fires
            # it for this session. Start the turn here so the ledger and its count stay current.
            if s.turn_id:
                s.turn += 1
            s.turn_id = turn_id
            s.ledger, s.ledger_dropped, s.turn_complete, s.turn_calls = [], 0, False, 0
        if call.name == ADVISOR_TOOL:
            return
        s.ledger.append(call)
        if len(s.ledger) > MAX_LEDGER:
            del s.ledger[0]
            s.ledger_dropped += 1


def add_advice(session_id: str, question: str, text: str) -> None:
    if not session_id:
        return
    with _lock:
        s = _session(session_id)
        s.advice.append(Advice(s.turn, question, text))


def snapshot(session_id: str | None) -> Session | None:
    """A copy of the session's state, safe to read without the lock; None if unknown."""
    with _lock:
        s = _sessions.get(session_id or "")
        if s is None:
            return None
        out = copy.copy(s)
        out.messages, out.ledger, out.advice = list(s.messages), list(s.ledger), list(s.advice)
        return out


def try_spend(session_id: str | None, *, turn_cap: int | None, session_cap: int) -> str | None:
    """Count one advisor call for this session, or say which cap refuses it (counting nothing).

    ``turn_cap`` None: the call does not count against the turn (the /advisor command).
    0 means unlimited for either cap. Every call counts toward the session total."""
    with _lock:
        s = _session(session_id) if session_id else Session()
        if turn_cap and s.turn_calls >= turn_cap:
            return f"advisor per-turn limit reached ({turn_cap} per turn)"
        if session_cap and s.session_calls >= session_cap:
            return f"advisor session limit reached ({session_cap} per session)"
        if turn_cap is not None:
            s.turn_calls += 1
        s.session_calls += 1
    return None


def drop(*session_ids: str) -> None:
    with _lock:
        for sid in session_ids:
            _sessions.pop(sid, None)


def rekey(old: str, new: str) -> None:
    """Compaction gave the session a new id: carry its state over."""
    if not old or not new or old == new:
        return
    with _lock:
        s = _sessions.pop(old, None)
        if s is not None and new not in _sessions:
            _sessions[new] = s


def _field(session_id: str | None, name: str) -> str:
    with _lock:
        s = _sessions.get(session_id or "")
        return str(getattr(s, name)) if s is not None else ""


def sender(session_id: str | None) -> str:
    return _field(session_id, "sender")


def model(session_id: str | None) -> str:
    """The executor model this session last ran on ("" before its first turn)."""
    return _field(session_id, "model")


def platform(session_id: str | None) -> str:
    return _field(session_id, "platform")


# Upstream's names, kept for the tests that pin its behaviour.
def remember(session_id: str, messages: list[Any], sender_id: str = "", model: str = "") -> None:
    begin_turn(session_id, messages, sender=sender_id, model=model)


def recall(session_id: str | None) -> list[Any]:
    """This session's history; empty for an unknown session, never another session's."""
    s = snapshot(session_id)
    return s.messages if s is not None else []


def text(content: object) -> str:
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


# ---------------------------------------------------------------- hooks
# Hermes passes payload fields as keywords and adds new ones over time: read with .get().

def on_post_tool_call(**kw: object) -> None:
    result = kw.get("result")
    result_text = result if isinstance(result, str) else ("" if result is None else str(result))
    status = str(kw.get("status") or "ok").lower()
    raw_duration = kw.get("duration_ms")
    duration = int(raw_duration) if isinstance(raw_duration, int | float) and not isinstance(raw_duration, bool) else 0
    record_tool(str(kw.get("session_id") or ""), ToolCall(
        name=str(kw.get("tool_name") or "?"), args=kw.get("args"),
        result=clip_middle(result_text, RESULT_KEEP), ok=status != "error",
        error=str(kw.get("error_message") or "") if status == "error" else "", duration_ms=duration,
    ), turn_id=str(kw.get("turn_id") or ""))


def on_post_llm_call(**kw: object) -> None:
    messages = kw.get("conversation_history")
    if isinstance(messages, list):
        end_turn(str(kw.get("session_id") or ""), messages)


def on_session_gone(**kw: object) -> None:
    """on_session_finalize, on_session_reset and on_session_delete. Not on_session_end,
    which Hermes fires at the end of every turn."""
    ids = [str(kw.get("session_id") or "")]
    deleted = kw.get("deleted_ids")
    if isinstance(deleted, list | tuple):
        ids += [str(d) for d in deleted]
    drop(*(i for i in ids if i))


def on_post_compaction(**kw: object) -> None:
    rekey(str(kw.get("old_session_id") or ""), str(kw.get("session_id") or ""))
