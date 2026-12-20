"""Adapter over Hermes' LLM access: the only module that touches Hermes internals."""

from __future__ import annotations

from typing import Any

from . import config


def call_model(s: config.Settings, messages: list[dict[str, Any]], purpose: str) -> tuple[str, str]:  # noqa: ARG001
    """Host-owned call (Hermes auth, fallback, accounting). Effort rides as reasoning_config."""
    from agent.auxiliary_client import call_llm  # noqa: PLC0415 - Hermes internals, only when called

    effort = s.reasoning_effort.lower()
    reasoning = {"enabled": True, "effort": effort} if effort and effort != "none" else None
    resp = call_llm(
        provider=(s.provider or None), model=(s.model or None), messages=messages,
        max_tokens=s.max_tokens, timeout=s.timeout_s, reasoning_config=reasoning,
    )
    choice = resp.choices[0].message
    text = choice.content or ""
    if not text.strip():
        # An empty answer is a failure, not advice: callers turn this into "advisor unavailable".
        reason = getattr(resp.choices[0], "finish_reason", None)
        thinking = len(str(getattr(choice, "reasoning", "") or ""))
        msg = (f"advisor model returned no text (finish_reason={reason}, reasoning_chars={thinking}, "
               f"effort={s.reasoning_effort})")
        raise RuntimeError(msg)
    return text, getattr(resp, "model", None) or s.model or "main"
