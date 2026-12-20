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

This module only registers; the logic lives in the sibling modules.
"""

from __future__ import annotations

import logging

try:
    from . import advisor, commands, config, gate, llm
except ImportError:  # imported bare (pytest collecting the repo root as a package)
    advisor = commands = config = gate = llm = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

TOOL_SCHEMA = {
    "name": "advisor",
    "description": (
        "Consult a stronger senior model before committing. It reads this conversation and returns "
        "a short plan, risks, and corrections. Use it for hard reasoning, ambiguous requirements, "
        "architecture or debugging dead-ends, and anything irreversible (money, deletes, prod, "
        "outbound messages). Don't use it for routine work."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "question": {
                "type": "string",
                "description": "What you want advice on, plus what you've tried or are about to do.",
            }
        },
        "required": ["question"],
    },
}


def register(ctx) -> None:
    if advisor is None or commands is None or config is None or gate is None or llm is None:
        raise ImportError("advisor must be loaded as a package")
    llm.bind(ctx)
    llm.register_tasks(ctx, config.load())
    ctx.register_tool(
        name="advisor", toolset="advisor", schema=TOOL_SCHEMA,
        handler=advisor.handle_tool, description="Consult the advisor model", emoji="🧭",
    )
    ctx.register_hook("pre_llm_call", gate.on_pre_llm_call)
    ctx.register_command(
        "advisor", handler=commands.handle_slash,
        description="Ask the advisor model about the current conversation", args_hint="<question>",
    )
    logger.info("advisor: registered tool, /advisor, pre_llm_call gate")
