"""Advisor strategy for Hermes Agent.

The main (executor) model runs the conversation. At decision points it consults a larger
advisor model, which reads a compact brief of the session and returns ranked suggestions or
``No suggestions.``. The executor keeps the turn and its model never changes, so its cached
prompt prefix survives.

Three entry points:
  * ``advisor`` tool       the executor asks for advice itself
  * ``/advisor <q>``       the user asks, from any surface
  * the gate               optional: a decision model reads each user message and either nudges
                           the executor to call the tool (``nudge``) or fetches the advice first
                           and injects it into the turn (``auto``)

This module only registers; the logic lives in the sibling modules. The tool's schema and
description are fixed at load and never change, whatever the settings: a tool definition
that changed mid-session would invalidate the executor's prompt cache.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Callable

try:
    from . import advisor, commands, config, gate, history, llm
except ImportError:  # imported bare, not as a package (pytest collecting the repo root)
    LOADED = False
else:
    LOADED = True

logger = logging.getLogger(__name__)

TOOL_DESCRIPTION = (
    "Consult a stronger advisor model. It reviews this conversation, including this turn's tool calls, "
    "and replies with ranked suggestions, or `No suggestions.`, which means proceed. Call it: before "
    "committing to an approach on a multi-step task, after initial orientation; when the same error recurs "
    "or progress stalls, and before changing approach; before irreversible actions (deletes, production "
    "changes, spending money, outbound messages); before declaring a non-trivial task done, after saving "
    "the work; before giving a detailed answer that needs deep world knowledge, with your draft as context, "
    "so it can correct facts and fill gaps. Do not call it for routine steps, single-fact questions, or "
    "twice for the same question. "
    "Give the advice serious weight. If direct evidence contradicts it, call once more naming the "
    "conflict rather than silently ignoring it."
)

TOOL_SCHEMA: dict[str, Any] = {
    "name": "advisor",
    "description": TOOL_DESCRIPTION,
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "What you need advice on, what you have tried, and what you are about to do.",
            },
            "stage": {
                "type": "string",
                "enum": ["plan", "stuck", "verify", "risk"],
                "description": ("plan: choosing an approach; stuck: a recurring error or stalled progress; "
                                "verify: checking finished work; risk: before an irreversible action."),
            },
            "context": {
                "type": "string",
                "description": ("Optional: the details you consider most relevant, such as your draft "
                                "(up to 12,000 characters)."),
            },
        },
        "required": ["question"],
    },
}

# Hooks past pre_llm_call; a host that rejects one still gets a working plugin.
OPTIONAL_HOOKS = ("post_tool_call", "post_llm_call", "on_session_finalize", "on_session_reset",
                  "on_session_delete", "post_compaction")


class HostContext(Protocol):
    """The registrars every Hermes PluginContext has; the plugin probes for the rest."""

    def register_tool(self, name: str, toolset: str, schema: dict[str, Any], handler: Callable[..., str],
                      **kwargs: object) -> object: ...

    def register_hook(self, hook_name: str, callback: Callable[..., object]) -> object: ...

    def register_command(self, name: str, handler: Callable[..., str], **kwargs: object) -> object: ...


def _optional_hooks() -> dict[str, Callable[..., None]]:
    return {
        "post_tool_call": history.on_post_tool_call,
        "post_llm_call": history.on_post_llm_call,
        # Not on_session_end: Hermes fires it at the end of every turn.
        "on_session_finalize": history.on_session_gone,
        "on_session_reset": history.on_session_gone,
        "on_session_delete": history.on_session_gone,
        "post_compaction": history.on_post_compaction,
    }


def register(ctx: HostContext) -> None:
    if not LOADED:
        msg = "hermes-advisor-tool must be loaded as a package"
        raise ImportError(msg)
    llm.bind(ctx)
    llm.register_tasks(ctx, config.load())
    ctx.register_tool(
        name="advisor", toolset="advisor", schema=TOOL_SCHEMA,
        handler=advisor.handle_tool, description="Consult the advisor model", emoji="🧭",
    )
    ctx.register_hook("pre_llm_call", gate.on_pre_llm_call)
    for name, callback in _optional_hooks().items():
        try:
            ctx.register_hook(name, callback)
        except Exception as exc:  # noqa: BLE001 - register() must not fail for an optional feature
            logger.warning("advisor: could not register the %s hook: %s", name, exc)
    ctx.register_command(
        "advisor", handler=commands.handle_slash,
        description="Ask the advisor model about this conversation, or show its status or brief",
        args_hint="<question> | status | brief [question]",
    )
    logger.info("advisor: registered the advisor tool, /advisor and %d hooks", 1 + len(OPTIONAL_HOOKS))
