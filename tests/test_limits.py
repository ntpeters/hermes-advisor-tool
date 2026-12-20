"""Caps and access: per turn, per hour, per session (auto only), allowed users, platforms."""

from __future__ import annotations

import dataclasses
import json

import pytest

from conftest import module

advisor = module("advisor")
commands = module("commands")
config = module("config")
history = module("history")
limits = module("limits")


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(history, "_sessions", type(history._sessions)())
    monkeypatch.setattr(limits, "_usage", {})


def _s(**over):
    return dataclasses.replace(config.DEFAULTS, **{"model": "big-model", **over})


def _turn(sid, n, sender=""):
    history.begin_turn(sid, [{"role": "user", "content": str(i)} for i in range(n)], sender=sender)


def test_per_turn_cap_resets_on_a_new_turn():
    s = _s(max_per_turn=3, max_per_hour=0)
    _turn("s", 1)
    assert [limits.permit("s", s, path="tool") for _ in range(3)] == [None, None, None]
    assert "per-turn" in limits.permit("s", s, path="tool")
    assert "per-turn" in limits.permit("s", s, path="auto")  # auto shares the turn's count
    assert limits.permit("s", s, path="command") is None    # the command does not
    _turn("s", 2)
    assert limits.permit("s", s, path="tool") is None


def test_hourly_cap_is_per_sender_across_sessions():
    s = _s(max_per_hour=2, max_per_turn=0)
    _turn("a", 1, sender="alice")
    _turn("b", 1, sender="alice")
    _turn("c", 1, sender="bob")
    assert limits.permit("a", s) is None and limits.permit("b", s) is None
    assert "hourly" in limits.permit("a", s)
    assert limits.permit("c", s) is None
    assert limits.used_this_hour("alice") == 2 and limits.used_this_hour("bob") == 1


def test_refused_call_counts_nothing():
    s = _s(max_per_hour=1, max_per_turn=1)
    _turn("s", 1)
    assert limits.permit("s", s) is None
    assert limits.permit("s", s) is not None
    assert limits.used_this_hour("") == 1 and history.snapshot("s").turn_calls == 1


def test_session_cap_stops_auto_only():
    s = _s(max_per_session=2, max_per_turn=0, max_per_hour=0)
    _turn("s", 1)
    assert limits.permit("s", s, path="tool") is None
    assert limits.permit("s", s, path="auto") is None
    assert "session limit" in limits.permit("s", s, path="auto")
    assert limits.permit("s", s, path="tool") is None
    assert limits.permit("s", s, path="command") is None


def test_allowed_users():
    s = _s(allowed_users=("alice",))
    _turn("in", 1, sender="alice")
    _turn("out", 1, sender="mallory")
    _turn("local", 1)
    assert limits.permit("in", s) is None
    assert "allowed users" in limits.permit("out", s)
    assert limits.permit("local", s) is None  # local sessions are the operator
    assert "allowed users" in limits.permit("local", s, sender="mallory")  # an explicit sender wins


def test_command_checks_the_sender_from_the_gateway(bound, monkeypatch):
    monkeypatch.setattr(config, "load", lambda: _s(allowed_users=("alice",)))

    class Source:
        user_id = "mallory"

    assert "allowed users" in commands.handle_slash("help me", session_id="x", source=Source())
    assert bound.llm.calls == []


def test_gate_platforms():
    assert limits.gate_platform_allowed("telegram", _s())
    s = _s(platforms=("telegram",))
    assert limits.gate_platform_allowed("Telegram", s) and not limits.gate_platform_allowed("discord", s)
    assert not limits.gate_platform_allowed("", s)


def test_tool_refuses_advisor_equal_to_main_model(bound):
    _turn("s", 1)
    history.begin_turn("s", [{"role": "user", "content": "x"}], model="big-model")
    out = json.loads(advisor.handle_tool({"question": "q"}, session_id="s"))
    assert "main model" in out["error"] and bound.llm.calls == []


def test_capped_tool_returns_continue_error(bound, monkeypatch):
    monkeypatch.setattr(config, "load", lambda: _s(max_per_turn=1))
    _turn("s", 1)
    advisor.handle_tool({"question": "q"}, session_id="s")
    out = json.loads(advisor.handle_tool({"question": "q"}, session_id="s"))
    assert "per-turn" in out["error"] and out["error"].endswith("Continue on your own judgment.")
    assert len(bound.llm.calls) == 1


@pytest.mark.parametrize("source", [{"user_id": "mallory", "chat_id": "c"}, type("S", (), {"user_id": "mallory"})()])
def test_brief_and_ask_check_the_sender_as_object_or_mapping(bound, monkeypatch, source):
    monkeypatch.setattr(config, "load", lambda: _s(allowed_users=("alice",)))
    _turn("s", 1)
    for line in ("brief", "brief why?", "what now?"):
        assert "allowed users" in commands.handle_slash(line, session_id="s", source=source)
    assert commands.handle_slash("brief", session_id="s").startswith("Brief:")  # local: the operator
    assert bound.llm.calls == []
