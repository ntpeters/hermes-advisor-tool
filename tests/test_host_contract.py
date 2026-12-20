"""The plugin against Hermes' real APIs, where Hermes is importable.

The other tests use a fake ctx. These check that the fake matches the real host: the
public LLM facade's keyword arguments and trust errors, the auxiliary task builder, the
redactor, and the tool registry's keyword filtering. Each test skips when the Hermes
module it needs cannot be imported. CI runs them against the latest Hermes release and
against main, with the Hermes checkout on PYTHONPATH.
"""

from __future__ import annotations

import inspect
import json

import pytest

from conftest import PKG, FakeCtx, module

advisor = module("advisor")
config = module("config")
gate = module("gate")
llm = module("llm")


class _Response:
    """Just enough of an OpenAI-shaped response for PluginLlm."""

    class _Choice:
        def __init__(self, text: str) -> None:
            self.message = type("M", (), {"content": text})()
            self.finish_reason = "stop"

    def __init__(self, text: str, model: str) -> None:
        self.choices = [self._Choice(text)]
        self.model = model
        self.usage = None


def _real_llm(*, allow_model: bool, seen: list[dict[str, object]]) -> object:
    plugin_llm = pytest.importorskip("agent.plugin_llm")
    policy = plugin_llm._TrustPolicy(plugin_id=config.PLUGIN_ID, allow_model_override=allow_model)

    def caller(**kwargs: object) -> tuple[str, str, object]:
        seen.append(kwargs)
        return "test-provider", str(kwargs.get("model_override") or "main"), _Response("No suggestions.", "real-model")

    return plugin_llm.make_plugin_llm_for_test(plugin_id=config.PLUGIN_ID, policy=policy, sync_caller=caller)


def test_complete_matches_the_real_facade():
    seen: list[dict[str, object]] = []
    ctx = FakeCtx()
    ctx.llm = _real_llm(allow_model=True, seen=seen)
    llm.bind(ctx)
    reply = llm.complete([{"role": "user", "content": "x"}], task="unregistered", model="big-model",
                         max_tokens=64, timeout=9.0, temperature=0.0, purpose="tool")
    assert reply.text == "No suggestions."
    (call,) = seen
    assert call["model_override"] == "big-model" and call["provider_override"] is None
    assert (call["max_tokens"], call["timeout"], call["temperature"], call["task"]) == (64, 9.0, 0.0, None)


def test_real_trust_error_becomes_llm_error():
    seen: list[dict[str, object]] = []
    ctx = FakeCtx()
    ctx.llm = _real_llm(allow_model=False, seen=seen)
    llm.bind(ctx)
    with pytest.raises(llm.LlmError, match="refused the model override"):
        llm.complete([], task="x", model="big-model", max_tokens=1, timeout=1)
    assert seen == []


def test_task_defaults_build_a_valid_entry():
    aux = pytest.importorskip("hermes_cli.plugins_aux_tasks")
    for key, defaults in ((config.ADVISOR_TASK, {"timeout": 180.0, "reasoning_effort": "high"}),
                          (config.GATE_TASK, {"timeout": 4.0, "reasoning_effort": "none"})):
        try:
            entry = aux.build_auxiliary_task_entry(config.PLUGIN_ID, config.PLUGIN_ID, key, display_name=key,
                                                   description="d", defaults=defaults, inherit_from=None,
                                                   registered={})
        except ImportError as exc:  # its built-in task list needs Hermes' dependencies
            pytest.skip(f"Hermes dependencies missing: {exc}")
        assert entry["defaults"]["reasoning_effort"] == defaults["reasoning_effort"]
        assert entry["defaults"]["provider"] == "auto" and entry["plugin"] == config.PLUGIN_ID


def test_real_redactor_accepts_the_call():
    redact = pytest.importorskip("agent.redact")
    params = inspect.signature(redact.redact_sensitive_text).parameters
    assert "force" in params
    out = redact.redact_sensitive_text("token sk-ant-api03-" + "a" * 40, force=True, file_read=True, secret_file=True,
                                       redact_url_credentials=True)
    assert "a" * 40 not in out


def test_registry_passes_session_id_to_the_tool_handler():
    registry = pytest.importorskip("tools.registry", exc_type=ImportError)
    ctx = FakeCtx()
    PKG.register(ctx)
    handler = ctx.tools["advisor"]["handler"]
    kept = registry._kwargs_accepted_by(handler, {"session_id": "s", "task_id": "t", "user_task": "u"})
    assert kept.get("session_id") == "s"
    assert "error" in json.loads(handler({"question": "q"}, **kept))


def test_hook_and_command_signatures_take_keywords():
    """Hermes calls hooks with keyword arguments only, and command handlers with the raw
    argument string plus the session keywords they declare."""
    ctx = FakeCtx()
    PKG.register(ctx)
    for callbacks in ctx.hooks.values():
        for callback in callbacks:
            sig = inspect.signature(callback)
            assert any(p.kind is p.VAR_KEYWORD for p in sig.parameters.values())
            assert all(p.kind in (p.KEYWORD_ONLY, p.VAR_KEYWORD) for p in sig.parameters.values())
    params = inspect.signature(ctx.commands["advisor"]["handler"]).parameters
    assert next(iter(params)) == "raw_args" and {"session_id", "source"} <= set(params)
