"""The Jev gate: score each user message and nudge or escalate hard ones."""

from __future__ import annotations

import logging
import os
from typing import Any, Optional

from . import advisor, config, history, limits

logger = logging.getLogger(__name__)

JEV_QUESTION = {
    "needs_advisor": {
        "type": "noul",
        "instructions": (
            "Would a fast, cheap AI assistant likely get this request wrong or handle it poorly without "
            "help from a stronger reasoning model? Yes if it needs multi-step reasoning, architecture or "
            "debugging judgment, strategy, careful tradeoffs, or touches money, production, credentials, "
            "deletion, or messages sent to other people. No for chit-chat, lookups, simple edits, "
            "status questions, acknowledgements."
        ),
    }
}


def _typesafe_key() -> str:
    """The profile's key. A multi-profile gateway keeps each profile's .env in a secret
    scope, not in os.environ, so a bare os.environ read finds nothing there."""
    try:
        from hermes_cli.config import get_env_value
        val = get_env_value("TYPESAFE_API_KEY")
        if val and val.strip():
            return val.strip()
    except Exception:
        logger.debug("advisor: scoped env read failed", exc_info=True)
    return os.environ.get("TYPESAFE_API_KEY", "").strip()


def jev_score(text: str, timeout: float = 4.0) -> Optional[float]:
    key = _typesafe_key()
    if not key:
        logger.info("advisor: jev gate skipped: no TYPESAFE_API_KEY for this profile")
        return None
    import httpx
    try:
        r = httpx.post("https://api.typesafe.ai/v1/systemone", timeout=timeout,
                       headers={"Authorization": f"Bearer {key}"},
                       json={"model": "jev-latest", "state": text[-6000:], "questions": JEV_QUESTION})
        r.raise_for_status()
        return float(r.json()["answers"]["needs_advisor"]["noul"])
    except Exception as exc:  # cost gate: fail open (no escalation)
        logger.info("advisor: jev gate skipped: %s", exc)
        return None


def on_pre_llm_call(session_id: str = "", user_message: Any = None, conversation_history=None,
                    platform: str = "", sender_id: str = "", **_: Any):
    messages = list(conversation_history or [])
    history.remember(session_id, messages, sender_id)
    s = config.settings()
    mode = str(s["mode"]).lower()
    logger.debug("advisor: gate hook platform=%s sender=%s mode=%s chars=%d",
                platform or "-", sender_id or "-", mode, len(history.text(user_message).strip()))
    if mode not in ("nudge", "auto"):
        return None
    if s["platforms"] and platform not in s["platforms"]:
        return None
    text = history.text(user_message).strip()
    if len(text) < int(s["min_message_chars"]):
        return None
    p = jev_score(text)
    if p is None or p < float(s["threshold"]):
        if p is not None:
            logger.info("advisor: gate p=%.2f below %.2f", p, float(s["threshold"]))
        return None
    if mode == "nudge":
        # No permit() here: the advisor tool checks the cap itself, so a nudge must not spend a slot.
        logger.info("advisor: gate p=%.2f -> nudge", p)
        return {"context": (f"[advisor] This request looks hard or high-stakes (p={p:.2f}). Call the "
                            "`advisor` tool with your question and draft plan before answering or acting.")}
    denied = limits.permit(session_id, s)
    if denied:
        logger.info("advisor: gate p=%.2f but %s", p, denied)
        return None
    logger.info("advisor: gate p=%.2f -> %s", p, mode)
    try:
        r = advisor.consult(f"The user just said:\n{text}\n\nHow should I handle this?", messages, purpose="auto")
    except Exception as exc:
        logger.warning("advisor: auto consult failed: %s", exc)
        return None
    return {"context": (f"[advisor guidance from {r['advisor_model']} — escalated automatically, p={p:.2f}. "
                        "Use it; the user did not write this.]\n" + r["advice"])}
