"""The /advisor slash command."""

from __future__ import annotations

import os

from . import advisor, config, history, limits


def handle_slash(raw_args: str) -> str:
    question = (raw_args or "").strip()
    if question in ("status", "config"):
        s = config.settings()
        return (f"advisor: {s['model']} (effort {s['reasoning_effort']}), gate mode {s['mode']}, "
                f"threshold {s['threshold']}, Jev key {'set' if os.environ.get('TYPESAFE_API_KEY') else 'missing'}")
    denied = limits.permit(history.last_session(), config.settings())
    if denied:
        return f"advisor: {denied}"
    try:
        r = advisor.consult(question, history.recall(None), purpose="slash")
        return f"🧭 Advisor ({r['advisor_model']}, {r['latency_ms']} ms)\n\n{r['advice']}"
    except Exception as exc:
        return f"advisor unavailable: {exc}"
