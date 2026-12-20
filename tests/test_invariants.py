"""Cache-warmth invariants and the acceptance criteria that can run without a live model.

The executor's prompt cache survives only if the plugin never changes what precedes the
current user message: the tool definition, the system prompt and earlier messages. These
tests drive the plugin through its real entry points (hooks, tool handler, command) the
way Hermes calls them.
"""

from __future__ import annotations

import copy
import dataclasses
import json

import pytest

from conftest import PKG, FakeCtx, module

advisor = module("advisor")
config = module("config")
gate = module("gate")
history = module("history")
limits = module("limits")
llm = module("llm")


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(history, "_sessions", type(history._sessions)())
    monkeypatch.setattr(limits, "_usage", {})


class CountingCtx(FakeCtx):
    def __init__(self) -> None:
        super().__init__()
        self.tool_registrations = 0

    def register_tool(self, *args, **kwargs):
        self.tool_registrations += 1
        super().register_tool(*args, **kwargs)


def _hooks(ctx, name):
    return ctx.hooks[name]


def _fire(ctx, name, **payload):
    return [cb(**payload) for cb in _hooks(ctx, name)]


def _turn(ctx, sid, messages, **kw):
    return _fire(ctx, "pre_llm_call", session_id=sid, user_message=messages[-1]["content"],
                 conversation_history=messages, platform="cli", model="small-model", **kw)


def test_tool_definition_is_fixed_whatever_happens(monkeypatch):
    ctx = CountingCtx()
    PKG.register(ctx)
    ctx.granted.add(llm.MODEL_GRANT)
    entry = ctx.tools["advisor"]
    frozen = json.dumps(entry["schema"], sort_keys=True)
    snapshot = copy.deepcopy(entry["schema"])
    handler = entry["handler"]
    states = [
        dataclasses.replace(config.DEFAULTS, model="big-model"),
        dataclasses.replace(config.DEFAULTS, model="big-model", enabled=False),
        dataclasses.replace(config.DEFAULTS, model="big-model", max_per_turn=1),
        config.DEFAULTS,  # not configured
        dataclasses.replace(config.DEFAULTS, model="other", gate=dataclasses.replace(config.GATE_DEFAULTS,
                                                                                    mode="auto")),
    ]
    cmd = ctx.commands["advisor"]["handler"]
    for s in states:
        monkeypatch.setattr(config, "load", lambda s=s: s)
        _turn(ctx, "s", [{"role": "user", "content": "hi"}])
        handler({"question": "q"}, session_id="s")
        handler({"question": "q"}, session_id="s")  # over the cap in the capped state
        for line in ("status", "brief", "help", "what now?"):
            cmd(line, session_id="s")
    assert ctx.tool_registrations == 1
    assert json.dumps(ctx.tools["advisor"]["schema"], sort_keys=True) == frozen
    assert ctx.tools["advisor"]["schema"] == snapshot


def test_disabled_or_capped_tool_returns_an_error_result(bound, monkeypatch):
    for s, needle in ((dataclasses.replace(config.DEFAULTS, model="big-model", enabled=False), "disabled"),
                      (dataclasses.replace(config.DEFAULTS, model="big-model", max_per_hour=1), "hourly")):
        monkeypatch.setattr(config, "load", lambda s=s: s)
        monkeypatch.setattr(limits, "_usage", {})
        out = [json.loads(advisor.handle_tool({"question": "q"}, session_id="s")) for _ in range(2)]
        assert needle in out[-1]["error"] and out[-1]["error"].endswith("Continue on your own judgment.")


def test_hooks_never_touch_the_messages_they_are_given(bound, monkeypatch):
    s = dataclasses.replace(config.DEFAULTS, model="big-model", gate=dataclasses.replace(
        config.GATE_DEFAULTS, mode="auto", base_url="http://localhost:8080/v1"))
    monkeypatch.setattr(config, "load", lambda: s)
    monkeypatch.setattr(gate, "_post_json", lambda *a: {"choices": [{"message": {"content": "YES"}}]})
    bound.llm.replies = ["1. [P2] Check the backup - restores fail"]
    messages = [{"role": "system", "content": "SYSTEM"}, {"role": "user", "content": "x" * 60}]
    before = copy.deepcopy(messages)
    results = _turn(bound, "s", messages)
    assert messages == before  # neither the system prompt nor earlier messages change
    # The only output is per-turn context, which Hermes appends to the current user message.
    assert all(r is None or set(r) == {"context"} for r in results)
    for name in ("post_tool_call", "post_llm_call", "post_compaction", "on_session_reset"):
        payload = {"session_id": "s", "conversation_history": messages, "tool_name": "t", "args": {},
                   "result": "r"}
        assert _fire(bound, name, **payload) == [None]
    assert messages == before


def test_gate_off_routine_session_makes_no_calls(bound, monkeypatch):
    """Acceptance: with the gate off, a routine multi-turn session makes zero advisor and gate calls."""
    http = []
    monkeypatch.setattr(gate, "_post_json", lambda *a: http.append(a) or {})
    messages = []
    for i in range(6):
        messages.append({"role": "user", "content": f"please refactor module {i} and run its tests carefully"})
        assert _turn(bound, "s", list(messages)) == [None]
        _fire(bound, "post_tool_call", session_id="s", tool_name="terminal", args={"command": "pytest"},
              result="3 passed", status="ok")
        messages.append({"role": "assistant", "content": f"done {i}"})
        _fire(bound, "post_llm_call", session_id="s", conversation_history=list(messages))
    assert bound.llm.calls == [] and http == []


def test_recurring_error_reaches_the_advisor_with_count_and_this_turns_calls(bound):
    """Acceptance: the brief carries a recurring error with its count and the turn's tool calls."""
    messages = [{"role": "user", "content": "deploy the service"}]
    _turn(bound, "s", messages)
    for attempt in range(3):
        _fire(bound, "post_tool_call", session_id="s", tool_name="terminal",
              args={"command": f"./deploy.sh --attempt {attempt}"}, result="Error: port 8443 already in use",
              status="error", error_message="Error: port 8443 already in use")
    _fire(bound, "post_tool_call", session_id="s", tool_name="read_file", args={"path": "deploy.sh"},
          result="#!/bin/sh\nexec server --port 8443", status="ok")
    bound.llm.replies = ["1. [P1] Stop the process holding port 8443 before retrying - the deploy cannot bind"]
    out = json.loads(bound.tools["advisor"]["handler"]({"question": "deploy keeps failing", "stage": "stuck"},
                                                       session_id="s"))
    assert out["advice"].startswith("1. [P1]")
    sent = bound.llm.calls[0]["messages"][1]["content"]
    assert "[error x3, turn 1]" in sent
    for attempt in range(3):
        assert f"--attempt {attempt}" in sent
    assert "read_file(path='deploy.sh') -> ok" in sent and "Stage: stuck" in sent


def test_tool_description_carries_the_timing_guidance_within_budget():
    """The description is paid for on every request: keep it under about 150 words."""
    text = PKG.TOOL_DESCRIPTION
    assert len(text.split()) < 150
    for trigger in ("before committing to an approach", "same error recurs", "before irreversible actions",
                    "before declaring a non-trivial task done", "detailed answer that needs deep world knowledge",
                    "Do not call it for routine steps", "No suggestions."):
        assert trigger in text
