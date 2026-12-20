"""The advisor call and the `advisor` tool handler."""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional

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


def consult(question: str, messages: List[Any], *, purpose: str) -> Dict[str, Any]:
    s = config.settings()
    transcript = brief.render_transcript(messages, int(s["transcript_chars"]))
    user = (f"<transcript>\n{transcript or '(empty)'}\n</transcript>\n\n"
            f"<executor_question>\n{question.strip() or 'What should I do next?'}\n</executor_question>")
    t0 = time.monotonic()
    text, model = llm.call_model(s, [{"role": "system", "content": ADVISOR_SYSTEM},
                                     {"role": "user", "content": user}], purpose)
    ms = int((time.monotonic() - t0) * 1000)
    logger.info("advisor: %s answered in %dms (%s)", model, ms, purpose)
    return {"advice": text.strip(), "advisor_model": model, "latency_ms": ms}


def handle_tool(args: Dict[str, Any], session_id: Optional[str] = None, **_: Any) -> str:
    question = str((args or {}).get("question", ""))
    denied = limits.permit(session_id, config.settings())
    if denied:
        return json.dumps({"error": f"{denied}. Continue on your own judgment."})
    try:
        return json.dumps(consult(question, history.recall(session_id), purpose="tool"), ensure_ascii=False)
    except Exception as exc:
        logger.warning("advisor: tool call failed: %s", exc)
        return json.dumps({"error": f"advisor unavailable: {exc}. Continue on your own judgment."})
