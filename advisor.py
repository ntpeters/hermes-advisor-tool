"""The advisor call and the `advisor` tool handler."""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from . import brief, config, history, limits, llm

logger = logging.getLogger(__name__)

ADVISOR_SYSTEM = (
    "You are the senior advisor to another AI agent (the executor). The executor is a cheaper model "
    "running the conversation below; it consults you only at hard or high-stakes points. Read the "
    "transcript and the executor's question, then give guidance the executor can act on now:\n"
    "1. The answer or plan, in concrete steps.\n"
    "2. Risks, wrong assumptions, or mistakes you see in what was done or proposed.\n"
    "3. Anything that needs the user's confirmation before acting.\n"
    "Be terse: under 400 words, no preamble, no restating the transcript. Do not do the work yourself "
    "and do not address the user; you are talking to the executor."
)


class NotConfiguredError(RuntimeError):
    """The settings don't allow a consult; the message says what to change."""


def check_ready(s: config.Settings, session_model: str = "") -> None:
    reason = config.not_configured_reason(s, session_model)
    if reason:
        raise NotConfiguredError(reason)
    missing = llm.missing_grants(s.provider, s.model)
    if missing:
        msg = (f"the advisor's provider/model settings need the {', '.join(missing)} capability; "
               f"grant it (see `hermes plugins capabilities {config.PLUGIN_ID}`) or configure "
               f"auxiliary.{config.ADVISOR_TASK} instead")
        raise NotConfiguredError(msg)


def make_brief(state: history.Session | None, question: str, *, stage: str = "", context: str = "",
               s: config.Settings) -> brief.Brief:
    env = brief.Env(cwd=llm.session_cwd(), platform=state.platform if state else "",
                    executor_model=state.model if state else "")
    return brief.build(state, question=question, stage=stage, context=context,
                       budget_tokens=s.context_budget_tokens, env=env, redact=llm.redact)


def consult(session_id: str | None, question: str, *, stage: str = "", context: str = "", purpose: str,
            s: config.Settings | None = None) -> dict[str, Any]:
    s = s or config.load()
    state = history.snapshot(session_id)
    check_ready(s, state.model if state else "")
    b = make_brief(state, question, stage=stage, context=context, s=s)
    t0 = time.monotonic()
    reply = llm.complete([{"role": "system", "content": ADVISOR_SYSTEM}, {"role": "user", "content": b.text}],
                         task=config.ADVISOR_TASK, provider=s.provider, model=s.model, max_tokens=s.max_tokens,
                         timeout=s.timeout_s, reasoning_effort=s.reasoning_effort, purpose=purpose)
    ms = int((time.monotonic() - t0) * 1000)
    if not reply.text.strip():
        msg = "advisor model returned no text"
        raise llm.LlmError(msg)
    model = reply.model or s.effective_model or "advisor"
    logger.info("advisor: %s answered in %dms (%s, brief %d tokens)", model, ms, purpose, b.tokens)
    return {"advice": reply.text.strip(), "advisor_model": model, "latency_ms": ms, "brief_tokens": b.tokens}


def handle_tool(args: dict[str, Any], session_id: str | None = None, **_: Any) -> str:
    args = args if isinstance(args, dict) else {}
    question = str(args.get("question") or "")
    stage = str(args.get("stage") or "").strip().lower()
    context = str(args.get("context") or "")[: brief.CONTEXT_LIMIT]
    s = config.load()
    try:
        check_ready(s, history.model(session_id))
    except NotConfiguredError as exc:
        return json.dumps({"error": f"advisor not available: {exc}. Continue on your own judgment."})
    denied = limits.permit(session_id, s)
    if denied:
        return json.dumps({"error": f"{denied}. Continue on your own judgment."})
    try:
        result = consult(session_id, question, stage=stage, context=context, purpose="tool", s=s)
    except Exception as exc:  # noqa: BLE001 - the executor gets an error result, never a raise
        logger.warning("advisor: tool call failed: %s", exc)
        return json.dumps({"error": f"advisor unavailable: {exc}. Continue on your own judgment."})
    return json.dumps(result, ensure_ascii=False)
