"""Adapter over Hermes' LLM access: the only module that touches Hermes internals."""

from __future__ import annotations

from typing import Any, Dict, List


def call_model(s: Dict[str, Any], messages: List[Dict[str, Any]], purpose: str):
    """Host-owned call (Hermes auth, fallback, accounting). Effort rides as reasoning_config."""
    from agent.auxiliary_client import call_llm
    effort = str(s.get("reasoning_effort") or "").strip().lower()
    reasoning = {"enabled": True, "effort": effort} if effort and effort != "none" else None
    resp = call_llm(
        provider=(s.get("provider") or None), model=(s.get("model") or None), messages=messages,
        max_tokens=int(s["max_tokens"]), timeout=float(s["timeout"]), reasoning_config=reasoning,
    )
    choice = resp.choices[0].message
    text = choice.content or ""
    if not text.strip():
        # An empty answer is a failure, not advice: callers turn this into "advisor unavailable".
        reason = getattr(resp.choices[0], "finish_reason", None)
        thinking = len(str(getattr(choice, "reasoning", "") or ""))
        raise RuntimeError(f"advisor model returned no text (finish_reason={reason}, reasoning_chars={thinking}, "
                           f"effort={s.get('reasoning_effort')})")
    return text, getattr(resp, "model", None) or s.get("model") or "main"
