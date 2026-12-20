"""The session store and its hooks: turn ledger, lifecycle, robustness to payload changes."""

from __future__ import annotations

import pytest

from conftest import PKG, FakeCtx, module

history = module("history")
gate = module("gate")


@pytest.fixture(autouse=True)
def fresh_store(monkeypatch):
    monkeypatch.setattr(history, "_sessions", type(history._sessions)())


def _user(text):
    return {"role": "user", "content": text}


def test_begin_turn_resets_ledger_and_turn_count():
    history.begin_turn("s", [_user("one")], sender="u1", platform="telegram", model="small", turn_id="t1")
    history.on_post_tool_call(session_id="s", tool_name="terminal", args={"command": "ls"}, result="a\nb",
                              status="ok", duration_ms=12)
    assert history.try_spend("s", turn_cap=3, session_cap=0) is None
    state = history.snapshot("s")
    assert state.turn == 1 and len(state.ledger) == 1 and state.turn_calls == 1
    assert (state.sender, state.platform, state.model) == ("u1", "telegram", "small")
    history.begin_turn("s", [_user("one"), {"role": "assistant", "content": "ok"}, _user("two")])
    state = history.snapshot("s")
    assert state.turn == 2 and state.ledger == [] and state.turn_calls == 0 and state.session_calls == 1
    assert state.sender == "u1"  # kept when a later turn carries none


def test_ledger_records_errors_and_skips_own_tool():
    history.begin_turn("s", [_user("go")])
    history.on_post_tool_call(session_id="s", tool_name="terminal", args={"command": "make"}, result="boom",
                              status="error", error_message="make: *** [all] Error 2")
    history.on_post_tool_call(session_id="s", tool_name="advisor", args={"question": "q"}, result="{}")
    (call,) = history.snapshot("s").ledger
    assert not call.ok and call.error == "make: *** [all] Error 2" and call.name == "terminal"


def test_ledger_is_bounded():
    history.begin_turn("s", [])
    for _ in range(history.MAX_LEDGER + 5):
        history.on_post_tool_call(session_id="s", tool_name="t", args={}, result="x" * 20000, status="ok")
    state = history.snapshot("s")
    assert len(state.ledger) == history.MAX_LEDGER and state.ledger_dropped == 5
    assert len(state.ledger[0].result) < history.RESULT_KEEP + 100 and "chars omitted" in state.ledger[0].result


def test_post_llm_call_folds_the_turn_in():
    history.begin_turn("s", [_user("go")])
    history.on_post_tool_call(session_id="s", tool_name="t", args={}, result="r", status="ok")
    full = [_user("go"), {"role": "assistant", "content": "done"}]
    history.on_post_llm_call(session_id="s", conversation_history=full, assistant_response="done")
    state = history.snapshot("s")
    assert state.messages == full and state.ledger == [] and state.turn_complete


def test_session_end_hooks_drop_and_compaction_rekeys():
    for sid in ("a", "b", "c", "d"):
        history.begin_turn(sid, [_user(sid)])
    history.on_session_gone(session_id="a", platform="cli")
    history.on_session_gone(session_id="x", reason="prune", deleted_ids=["b", "c"])
    assert history.snapshot("a") is None and history.snapshot("b") is None and history.snapshot("c") is None
    history.add_advice("d", "q", "1. [P1] Do it - because")
    history.on_post_compaction(session_id="d2", old_session_id="d", kind="auto")
    assert history.snapshot("d") is None and history.snapshot("d2").advice[0].question == "q"
    history.on_post_compaction(session_id="d2", old_session_id="")  # no rotation: nothing moves
    assert history.snapshot("d2") is not None


def test_caps_count_per_turn_and_per_session():
    history.begin_turn("s", [_user("go")])
    assert history.try_spend("s", turn_cap=2, session_cap=0) is None
    assert history.try_spend("s", turn_cap=2, session_cap=0) is None
    assert "per-turn" in history.try_spend("s", turn_cap=2, session_cap=0)
    assert history.try_spend("s", turn_cap=None, session_cap=0) is None  # a command: not per turn
    history.begin_turn("s", [_user("go"), _user("again")])
    assert history.snapshot("s").turn_calls == 0 and history.snapshot("s").session_calls == 3
    assert "session limit" in history.try_spend("s", turn_cap=2, session_cap=3)
    assert history.snapshot("s").session_calls == 3  # a refusal counts nothing


@pytest.mark.parametrize("payload", [
    {},
    {"session_id": None, "tool_name": None, "result": None, "status": None, "duration_ms": "fast"},
    {"session_id": "s", "result": {"structured": True}, "brand_new_field": [1, 2]},
])
def test_hooks_tolerate_missing_and_unknown_fields(payload):
    history.on_post_tool_call(**payload)
    history.on_post_llm_call(**payload)
    history.on_session_gone(**payload)
    history.on_post_compaction(**payload)
    gate.on_pre_llm_call(**payload)


def test_every_registered_hook_tolerates_an_empty_payload(ctx: FakeCtx):
    PKG.register(ctx)
    for callbacks in ctx.hooks.values():
        for callback in callbacks:
            callback()  # nothing at all
            callback(session_id="s", unknown_future_field=object())
    module("llm").bind(None)


def test_a_turn_without_pre_llm_call_starts_from_post_tool_call():
    history.begin_turn("s", [_user("one")], turn_id="t1")
    history.on_post_tool_call(session_id="s", turn_id="t1", tool_name="a", args={}, result="r")
    assert history.try_spend("s", turn_cap=3, session_cap=0) is None
    # Hermes skipped pre_llm_call for turn t2 (suppressed after a timeout, or never fired).
    history.on_post_tool_call(session_id="s", turn_id="t2", tool_name="b", args={}, result="r")
    state = history.snapshot("s")
    assert [c.name for c in state.ledger] == ["b"] and state.turn == 2 and state.turn_calls == 0
    # A session that never had a pre_llm_call keeps a ledger per turn too.
    history.on_post_tool_call(session_id="fresh", turn_id="x1", tool_name="a", args={}, result="r")
    history.on_post_tool_call(session_id="fresh", turn_id="x2", tool_name="b", args={}, result="r")
    assert [c.name for c in history.snapshot("fresh").ledger] == ["b"]
    # The advisor's own call is not in the ledger, but it still marks the new turn.
    history.on_post_tool_call(session_id="s", turn_id="t3", tool_name="advisor", args={}, result="{}")
    assert history.snapshot("s").ledger == [] and history.snapshot("s").turn_id == "t3"
