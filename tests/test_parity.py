"""Upstream v0.1.1 behaviour that carries over: the history store, permit() and the command."""

from __future__ import annotations

import dataclasses
import json

from conftest import PKG, FakeCtx, module

config = module("config")
history = module("history")
brief = module("brief")
limits = module("limits")
advisor = module("advisor")
commands = module("commands")
llm = module("llm")


def _settings(**over):
    return lambda: dataclasses.replace(config.DEFAULTS, **{"model": "big-model", **over})


def test_register_wires_tool_hook_and_command(ctx: FakeCtx):
    PKG.register(ctx)
    assert set(ctx.tools) == {"advisor"} and ctx.tools["advisor"]["toolset"] == "advisor"
    assert "pre_llm_call" in ctx.hooks
    assert set(ctx.commands) == {"advisor"}
    llm.bind(None)


def test_transcript_keeps_tail_and_tool_calls():
    msgs = [{"role": "system", "content": "SYS"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"function": {"name": "terminal", "arguments": "{\"command\":\"ls\"}"}}]},
            {"role": "tool", "content": "x" * 5000}]
    t = brief.render_transcript(msgs, 100000)
    assert "SYS" not in t and "terminal(" in t and "[truncated]" in t
    assert len(brief.render_transcript(msgs, 300)) < 400


def test_history_store_lru_and_isolation(monkeypatch):
    monkeypatch.setattr(history, "_history", type(history._history)())
    for i in range(history._MAX_SESSIONS + 3):
        history.remember(f"lru{i}", [{"role": "user", "content": str(i)}])
    assert "lru0" not in history._history and len(history._history) == history._MAX_SESSIONS
    assert history.recall("lru5") == [{"role": "user", "content": "5"}]
    # An unknown session sees nothing, never the last-active session's transcript.
    assert history.recall("unknown") == [] and history.recall(None) == []
    history.remember("", [{"role": "user", "content": "ignored"}])
    assert history.recall("") == []


def test_message_text_handles_parts_and_images():
    assert history.text([{"type": "text", "text": "a"}, {"type": "image_url"}, "b"]) == "a\n[image]\nb"
    assert history.text(None) == ""


def test_tool_uses_session_history_and_reports_errors(bound):
    history.remember("s4", [{"role": "user", "content": "context-marker"}])
    bound.llm.replies = ["advice", RuntimeError("boom")]
    r = json.loads(advisor.handle_tool({"question": "q"}, session_id="s4"))
    assert r["advice"] == "advice" and "context-marker" in bound.llm.calls[0]["messages"][1]["content"]
    assert "boom" in json.loads(advisor.handle_tool({"question": "q"}, session_id="s4"))["error"]


def test_permit_allowlist_and_hourly_cap(monkeypatch):
    monkeypatch.setattr(limits, "_usage", {})
    s = dataclasses.replace(config.DEFAULTS, allowed_users=("alice",), max_per_hour=2)
    history.remember("out", [], "mallory")
    assert "restricted" in limits.permit("out", s)
    history.remember("in", [], "alice")
    assert limits.permit("in", s) is None
    assert limits.permit("in", s) is None
    assert "limit" in limits.permit("in", s)
    # Local sessions carry no sender id: they are the operator, allowed past the list.
    history.remember("local1", [])
    assert limits.permit("local1", s) is None
    assert limits.permit("local1", dataclasses.replace(s, max_per_hour=0)) is None


def test_tool_respects_allowlist_and_cap(bound, monkeypatch):
    monkeypatch.setattr(limits, "_usage", {})
    monkeypatch.setattr(config, "load", _settings(allowed_users=("alice",), max_per_hour=1))
    bound.llm.replies = ["ok", "ok"]
    history.remember("tool-out", [], "mallory")
    assert "restricted" in json.loads(advisor.handle_tool({"question": "q"}, session_id="tool-out"))["error"]
    history.remember("tool-in", [], "alice")
    assert json.loads(advisor.handle_tool({"question": "q"}, session_id="tool-in"))["advice"] == "ok"
    assert "limit" in json.loads(advisor.handle_tool({"question": "q"}, session_id="tool-in"))["error"]


def test_command_parsing(bound, monkeypatch):
    monkeypatch.setattr(limits, "_usage", {})
    for word in ("status", "config", "  status  "):
        assert commands.handle_slash(word).startswith("Advisor: ")
    assert commands.handle_slash("help").startswith("Usage:")
    bound.llm.replies = ["plan", "plan"]
    reply = commands.handle_slash("  is this safe?  ")
    assert reply.startswith("🧭 Advisor (big-model,") and reply.endswith("plan")
    assert "<executor_question>\nis this safe?\n</executor_question>" in bound.llm.calls[0]["messages"][1]["content"]
    commands.handle_slash("")
    assert "What should I do next?" in bound.llm.calls[1]["messages"][1]["content"]


def test_command_uses_its_own_session(bound):
    history.remember("theirs", [{"role": "user", "content": "other-user-secret"}], "mallory")
    bound.llm.replies = ["ok"]
    commands.handle_slash("what now?", session_id="mine")
    assert "other-user-secret" not in bound.llm.calls[0]["messages"][1]["content"]
