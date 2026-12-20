"""Upstream v0.1.1 behaviour, pinned before the refactor changes it."""

from __future__ import annotations

import json

from conftest import PKG, FakeCtx, module

config = module("config")
history = module("history")
brief = module("brief")
limits = module("limits")
advisor = module("advisor")
commands = module("commands")
gate = module("gate")
llm = module("llm")


def _settings(**over):
    return lambda: {**config.DEFAULTS, **over}


def test_register_wires_tool_hook_and_command(ctx: FakeCtx):
    PKG.register(ctx)
    assert set(ctx.tools) == {"advisor"} and ctx.tools["advisor"]["toolset"] == "advisor"
    assert set(ctx.hooks) == {"pre_llm_call"}
    assert set(ctx.commands) == {"advisor"}


def test_transcript_keeps_tail_and_tool_calls():
    msgs = [{"role": "system", "content": "SYS"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "",
             "tool_calls": [{"function": {"name": "terminal", "arguments": "{\"command\":\"ls\"}"}}]},
            {"role": "tool", "content": "x" * 5000}]
    t = brief.render_transcript(msgs, 100000)
    assert "SYS" not in t and "terminal(" in t and "[truncated]" in t
    assert len(brief.render_transcript(msgs, 300)) < 400


def test_history_store_lru_and_fallback(monkeypatch):
    monkeypatch.setattr(history, "_history", type(history._history)())
    for i in range(history._MAX_SESSIONS + 3):
        history.remember(f"lru{i}", [{"role": "user", "content": str(i)}])
    assert "lru0" not in history._history and len(history._history) == history._MAX_SESSIONS
    assert history.recall("lru5") == [{"role": "user", "content": "5"}]
    last = f"lru{history._MAX_SESSIONS + 2}"
    assert history.recall("unknown") == history.recall(last)
    history.remember("", [{"role": "user", "content": "ignored"}])
    assert history.last_session() == last


def test_message_text_handles_parts_and_images():
    assert history.text([{"type": "text", "text": "a"}, {"type": "image_url"}, "b"]) == "a\n[image]\nb"
    assert history.text(None) == ""


def test_gate_off_and_short_messages_never_score(monkeypatch):
    calls = []
    monkeypatch.setattr(gate, "jev_score", lambda text: calls.append(text) or 0.99)
    monkeypatch.setattr(config, "settings", _settings(mode="off"))
    assert gate.on_pre_llm_call("s1", "please redesign the whole billing system", []) is None
    monkeypatch.setattr(config, "settings", _settings(mode="nudge"))
    assert gate.on_pre_llm_call("s1", "ok thanks", []) is None
    assert calls == []


def test_nudge_and_auto(monkeypatch):
    monkeypatch.setattr(gate, "jev_score", lambda text: 0.9)
    monkeypatch.setattr(config, "settings", _settings(mode="nudge"))
    out = gate.on_pre_llm_call("s2", "should we migrate prod database to postgres tonight?",
                               [{"role": "user", "content": "hi"}])
    assert "advisor" in out["context"]
    monkeypatch.setattr(config, "settings", _settings(mode="auto"))
    monkeypatch.setattr(llm, "call_model", lambda s, m, p: ("Do a dry run first.", "big-model"))
    out = gate.on_pre_llm_call("s2", "should we migrate prod database to postgres tonight?", [])
    assert "Do a dry run first." in out["context"]


def test_gate_fails_open(monkeypatch):
    monkeypatch.setattr(gate, "jev_score", lambda text: None)
    monkeypatch.setattr(config, "settings", _settings(mode="auto"))
    assert gate.on_pre_llm_call("s3", "a long and quite complicated request here", []) is None


def test_tool_uses_session_history_and_reports_errors(monkeypatch):
    seen = {}
    history.remember("s4", [{"role": "user", "content": "context-marker"}])

    def fake(s, m, p):
        seen["user"] = m[1]["content"]
        return ("advice", "big-model")

    monkeypatch.setattr(llm, "call_model", fake)
    r = json.loads(advisor.handle_tool({"question": "q"}, session_id="s4"))
    assert r["advice"] == "advice" and "context-marker" in seen["user"]

    def boom(*_a):
        raise RuntimeError("boom")

    monkeypatch.setattr(llm, "call_model", boom)
    assert "error" in json.loads(advisor.handle_tool({"question": "q"}, session_id="s4"))


def test_permit_allowlist_and_hourly_cap(monkeypatch):
    monkeypatch.setattr(limits, "_usage", {})
    s = {**config.DEFAULTS, "allowed_users": ["alice"], "max_per_hour": 2}
    history.remember("out", [], "mallory")
    assert "restricted" in limits.permit("out", s)
    history.remember("in", [], "alice")
    assert limits.permit("in", s) is None
    assert limits.permit("in", s) is None
    assert "limit" in limits.permit("in", s)
    # Local sessions carry no sender id: they are the operator, allowed past the list.
    history.remember("local1", [])
    assert limits.permit("local1", s) is None
    assert limits.permit("local1", {**s, "max_per_hour": 0}) is None


def test_tool_respects_allowlist_and_cap(monkeypatch):
    monkeypatch.setattr(limits, "_usage", {})
    monkeypatch.setattr(llm, "call_model", lambda s, m, p: ("ok", "big-model"))
    monkeypatch.setattr(config, "settings", _settings(allowed_users=["alice"], max_per_hour=1))
    history.remember("tool-out", [], "mallory")
    assert "restricted" in json.loads(advisor.handle_tool({"question": "q"}, session_id="tool-out"))["error"]
    history.remember("tool-in", [], "alice")
    assert json.loads(advisor.handle_tool({"question": "q"}, session_id="tool-in"))["advice"] == "ok"
    assert "limit" in json.loads(advisor.handle_tool({"question": "q"}, session_id="tool-in"))["error"]


def test_command_parsing(monkeypatch):
    monkeypatch.setattr(limits, "_usage", {})
    monkeypatch.setattr(config, "settings", _settings())
    for word in ("status", "config", "  status  "):
        assert commands.handle_slash(word).startswith("advisor: ")
    asked = []
    monkeypatch.setattr(llm, "call_model", lambda s, m, p: asked.append(m[1]["content"]) or ("plan", "big-model"))
    reply = commands.handle_slash("  is this safe?  ")
    assert reply.startswith("🧭 Advisor (big-model,") and reply.endswith("plan")
    assert "<executor_question>\nis this safe?\n</executor_question>" in asked[0]
    commands.handle_slash("")
    assert "What should I do next?" in asked[1]
