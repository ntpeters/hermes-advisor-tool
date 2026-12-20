"""Test harness: load the plugin as a package, and give it a fake Hermes ``ctx``.

No test touches the network or a real Hermes install: the LLM, the gate and the
config are replaced per test.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from typing import Any, Callable

import pytest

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


class FakeCtx:
    """The parts of Hermes' PluginContext the plugin uses, recording each registration."""

    def __init__(self) -> None:
        self.tools: dict[str, dict[str, Any]] = {}
        self.hooks: dict[str, list[Callable[..., Any]]] = {}
        self.commands: dict[str, dict[str, Any]] = {}

    def register_tool(self, name: str, toolset: str, schema: dict[str, Any], handler: Callable[..., Any],
                      **kwargs: Any) -> None:
        self.tools[name] = {"toolset": toolset, "schema": schema, "handler": handler, **kwargs}

    def register_hook(self, hook_name: str, callback: Callable[..., Any], **_: Any) -> None:
        self.hooks.setdefault(hook_name, []).append(callback)

    def register_command(self, name: str, handler: Callable[..., Any], **kwargs: Any) -> None:
        self.commands[name] = {"handler": handler, **kwargs}


@pytest.fixture
def ctx() -> FakeCtx:
    return FakeCtx()
