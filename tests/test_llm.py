"""The host adapter: public ctx.llm first, task slots, capability probing, fallbacks."""

from __future__ import annotations

import dataclasses
import json
import sys
import types

import pytest

from conftest import PKG, ROOT, FakeCtx, MinimalCtx, module

config = module("config")
llm = module("llm")
advisor = module("advisor")
commands = module("commands")
history = module("history")


def test_registers_task_slots_with_settings_defaults(ctx: FakeCtx, monkeypatch):
    s = dataclasses.replace(config.DEFAULTS, reasoning_effort="medium", timeout_s=90,
                            gate=dataclasses.replace(config.GATE_DEFAULTS, timeout_s=3))
    monkeypatch.setattr(config, "load", lambda: s)
    PKG.register(ctx)
    assert ctx.aux_tasks[config.ADVISOR_TASK]["defaults"] == {"timeout": 90, "reasoning_effort": "medium"}
    assert ctx.aux_tasks[config.GATE_TASK]["defaults"] == {"timeout": 3, "reasoning_effort": "none"}
    assert llm.has_task(config.ADVISOR_TASK)
    llm.bind(None)


def test_effort_none_is_omitted(ctx: FakeCtx, monkeypatch):
    monkeypatch.setattr(config, "load", lambda: dataclasses.replace(config.DEFAULTS, reasoning_effort="none"))
    PKG.register(ctx)
    assert "reasoning_effort" not in ctx.aux_tasks[config.ADVISOR_TASK]["defaults"]
    llm.bind(None)


def test_complete_uses_public_api_and_task(bound):
    bound.llm.replies = ["hi"]
    reply = llm.complete([{"role": "user", "content": "x"}], task=config.ADVISOR_TASK, model="big-model",
                         max_tokens=10, timeout=5, purpose="tool")
    assert reply.text == "hi" and reply.model == "big-model"
    call = bound.llm.calls[0]
    assert call["task"] == config.ADVISOR_TASK and call["model"] == "big-model" and call["provider"] is None
    assert (call["max_tokens"], call["timeout"], call["purpose"]) == (10, 5, f"{config.PLUGIN_ID}.tool")


def test_unregistered_task_is_not_passed(bound):
    llm.complete([], task="someone_elses_task", max_tokens=1, timeout=1)
    assert bound.llm.calls[0]["task"] is None


def test_trust_error_becomes_actionable(bound):
    class PluginLlmTrustError(PermissionError):
        pass

    bound.llm.replies = [PluginLlmTrustError("cannot override the model")]
    with pytest.raises(llm.LlmError, match=r"llm\.model_override"):
        llm.complete([], task=config.ADVISOR_TASK, model="big-model", max_tokens=1, timeout=1)


def test_missing_grant_refuses_before_calling(bound):
    bound.granted.clear()
    s = dataclasses.replace(config.DEFAULTS, model="big-model", provider="other")
    with pytest.raises(advisor.NotConfiguredError, match=r"llm\.provider_override, llm\.model_override"):
        advisor.check_ready(s)
    bound.granted |= {llm.PROVIDER_GRANT, llm.MODEL_GRANT}
    advisor.check_ready(s)
    assert "NOT granted" not in commands.status()


def test_status_reports_missing_grant(bound):
    assert f"capability {llm.MODEL_GRANT}: granted" in commands.status()
    bound.granted.clear()
    assert f"capability {llm.MODEL_GRANT}: NOT granted" in commands.status()


def test_unconfigured_tool_returns_error_without_calling(bound, monkeypatch):
    monkeypatch.setattr(config, "load", lambda: config.DEFAULTS)
    out = json.loads(advisor.handle_tool({"question": "q"}, session_id="cfg"))
    assert "no advisor model" in out["error"] and "own judgment" in out["error"]
    history.remember("same", [], model="big-model")
    monkeypatch.setattr(config, "load", lambda: dataclasses.replace(config.DEFAULTS, model="big-model"))
    assert "main model" in json.loads(advisor.handle_tool({"question": "q"}, session_id="same"))["error"]
    assert bound.llm.calls == []


def test_fallback_to_internal_call_llm(monkeypatch):
    llm.bind(MinimalCtx())
    seen = {}

    def call_llm(**kwargs):
        seen.update(kwargs)
        msg = types.SimpleNamespace(content="fallback text")
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg)], model="m-from-host")

    fake = types.ModuleType("agent.auxiliary_client")
    fake.call_llm = call_llm
    monkeypatch.setitem(sys.modules, "agent", types.ModuleType("agent"))
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", fake)
    reply = llm.complete([], task=config.ADVISOR_TASK, model="m", max_tokens=5, timeout=2, reasoning_effort="high")
    assert (reply.text, reply.model) == ("fallback text", "m-from-host")
    assert seen["reasoning_config"] == {"enabled": True, "effort": "high"} and seen["model"] == "m"
    llm.bind(None)


def test_no_host_at_all_raises_llm_error(monkeypatch):
    llm.bind(None)
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", None)
    with pytest.raises(llm.LlmError):
        llm.complete([], task="x", max_tokens=1, timeout=1)


def test_register_succeeds_with_minimal_ctx():
    ctx = MinimalCtx()
    PKG.register(ctx)
    assert "tool:advisor" in ctx.registered and "command:advisor" in ctx.registered
    assert llm.has_capability(llm.MODEL_GRANT) is None
    assert llm.redact("sk-live-SECRET") == "sk-live-SECRET"
    llm.bind(None)


def test_redact_forces_and_withholds_on_failure(ctx: FakeCtx):
    llm.bind(ctx)
    assert llm.redact("key sk-live-SECRET") == "key «redacted:sk-…»"

    def broken(text, *, force=False):
        msg = "bad pattern"
        raise ValueError(msg)

    ctx.redact_text = broken
    assert "withheld" in llm.redact("anything")
    llm.bind(None)


def test_secret_reads_environment_outside_hermes(monkeypatch):
    monkeypatch.setitem(sys.modules, "agent.secret_scope", None)
    monkeypatch.setenv("ADVISOR_TEST_KEY", " value ")
    assert llm.secret("ADVISOR_TEST_KEY") == "value"
    assert llm.secret("") == ""


def _manifest_list(key):
    """A top-level block list from plugin.yaml, without a YAML parser (stdlib only)."""
    lines = (ROOT / "plugin.yaml").read_text().splitlines()
    start = lines.index(f"{key}:") + 1
    items = []
    for line in lines[start:]:
        if not line.startswith("  - "):
            break
        items.append(line[4:].strip())
    return items


def test_manifest_declares_what_register_registers(ctx: FakeCtx):
    PKG.register(ctx)
    assert sorted(_manifest_list("provides_hooks")) == sorted(ctx.hooks)
    assert _manifest_list("provides_tools") == list(ctx.tools)
    assert sorted(_manifest_list("capabilities")) == sorted([llm.PROVIDER_GRANT, llm.MODEL_GRANT])
