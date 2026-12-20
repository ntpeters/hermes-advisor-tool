"""Test harness: load the plugin as a package, and give it a fake Hermes ``ctx``.

No test touches the network or a real Hermes install: the LLM, the gate and the
config are replaced per test.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    import types
    from collections.abc import Callable

ROOT = Path(__file__).resolve().parents[1]
PKG_NAME = "hermes_advisor_tool"


def load_package() -> types.ModuleType:
    if PKG_NAME in sys.modules:
        return sys.modules[PKG_NAME]
    spec = importlib.util.spec_from_file_location(
        PKG_NAME, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    assert spec is not None and spec.loader is not None
    pkg = importlib.util.module_from_spec(spec)
    sys.modules[PKG_NAME] = pkg
    spec.loader.exec_module(pkg)
    return pkg


PKG = load_package()


def module(name: str) -> types.ModuleType:
    return sys.modules[f"{PKG_NAME}.{name}"]


class FakeResult:
    def __init__(self, text: str, model: str, provider: str = "fake") -> None:
        self.text, self.model, self.provider = text, model, provider


class FakeLlm:
    """ctx.llm: records each call and answers from a queue (or a callable)."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self.replies: list[Any] = []
        self.model = "big-model"

    def complete(self, messages: list[dict[str, Any]], **kwargs: Any) -> FakeResult:
        self.calls.append({"messages": messages, **kwargs})
        reply = self.replies.pop(0) if self.replies else "No suggestions."
        if isinstance(reply, BaseException):
            raise reply
        if callable(reply):
            reply = reply(messages, **kwargs)
        return FakeResult(reply, kwargs.get("model") or self.model)


class FakeCtx:
    """The parts of Hermes' PluginContext the plugin uses, recording each registration."""

    def __init__(self) -> None:
        self.tools: dict[str, dict[str, Any]] = {}
        self.hooks: dict[str, list[Callable[..., Any]]] = {}
        self.commands: dict[str, dict[str, Any]] = {}
        self.aux_tasks: dict[str, dict[str, Any]] = {}
        self.granted: set[str] = set()
        self.llm = FakeLlm()

    def register_auxiliary_task(self, key: str, **kwargs: Any) -> None:
        self.aux_tasks[key] = kwargs

    def has_capability(self, capability: str) -> bool:
        return capability in self.granted

    def redact_text(self, text: str, *, force: bool = False) -> str:
        assert force, "text leaving the machine must be force-redacted"
        return text.replace("sk-live-SECRET", "«redacted:sk-…»")

    def register_tool(self, name: str, toolset: str, schema: dict[str, Any], handler: Callable[..., Any],
                      **kwargs: Any) -> None:
        self.tools[name] = {"toolset": toolset, "schema": schema, "handler": handler, **kwargs}

    def register_hook(self, hook_name: str, callback: Callable[..., Any], **_: Any) -> None:
        self.hooks.setdefault(hook_name, []).append(callback)

    def register_command(self, name: str, handler: Callable[..., Any], **kwargs: Any) -> None:
        self.commands[name] = {"handler": handler, **kwargs}


class MinimalCtx:
    """Only the three registrars: an older or stripped-down host."""

    def __init__(self) -> None:
        self.registered: list[str] = []

    def register_tool(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.registered.append(f"tool:{name}")

    def register_hook(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.registered.append(f"hook:{name}")

    def register_command(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.registered.append(f"command:{name}")


@pytest.fixture
def ctx() -> FakeCtx:
    return FakeCtx()


@pytest.fixture
def bound(ctx: FakeCtx, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A FakeCtx the plugin is registered on, with an advisor model configured. Patches go
    through monkeypatch, so they unwind in order with a test's own."""
    config, llm = module("config"), module("llm")
    PKG.register(ctx)
    ctx.granted.add(llm.MODEL_GRANT)  # the configured model is an override
    settings = dataclasses.replace(config.DEFAULTS, model="big-model")
    monkeypatch.setattr(config, "load", lambda: settings)
    yield ctx
    llm.bind(None)


@pytest.fixture(autouse=True)
def no_real_config(monkeypatch):
    """No test reads the machine's Hermes config: settings come from the test."""
    monkeypatch.setattr(module("config"), "config_source", dict)


@pytest.fixture(autouse=True)
def unbind_host():
    """Whatever a test registered on, the next one starts with no host bound."""
    yield
    module("llm").bind(None)
