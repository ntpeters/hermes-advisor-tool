"""The /advisor slash command: plain text replies, usable from every Hermes surface."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit

from . import advisor, config, history, limits

USAGE = (
    "Usage:\n"
    "  /advisor <question>   ask the advisor about this conversation\n"
    "  /advisor status       show the configuration and usage"
)


def endpoint_label(url: str) -> str:
    """scheme://host[:port] of an endpoint: never its path, query or credentials."""
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
        port = f":{parts.port}" if parts.port else ""
    except ValueError:
        return "(invalid URL)"
    return f"{parts.scheme}://{host}{port}" if parts.scheme and host else "(invalid URL)"


def _gate_line(g: config.GateSettings) -> str:
    if g.mode == "off":
        return "Gate: off"
    if g.target == "endpoint":
        target = f"endpoint {endpoint_label(g.base_url)}, model {g.model or '(server default)'}"
    elif g.target == "hermes":
        target = f"Hermes {g.provider or 'main provider'}/{g.model or 'main model'}"
    else:
        return f"Gate: {g.mode}, but not configured (set gate.base_url, or gate.provider / gate.model); inactive"
    scoring = f"logprob, threshold {g.threshold:g}" if g.score_mode == "logprob" else "binary"
    line = f"Gate: {g.mode} via {target}; {scoring}; skips messages under {g.min_message_chars} chars"
    if g.api_key_env:
        line += f"; key from ${g.api_key_env}"
    return line


def status(session_id: str = "", sender: str = "") -> str:
    s = config.load()
    model = s.effective_model or "(not configured)"
    reason = config.not_configured_reason(s, history.model(session_id))
    route = "plugin settings" if s.model else f"auxiliary.{config.ADVISOR_TASK}"
    effort = s.reasoning_effort or "none"
    per = lambda n, unit: f"{n} per {unit}" if n else f"unlimited per {unit}"  # noqa: E731
    lines = [
        f"Advisor: {model} ({route}); {'ready' if not reason else reason}",
        f"  reasoning effort {effort}, max tokens {s.max_tokens}, timeout {s.timeout_s:g} s, "
        f"brief budget {s.context_budget_tokens} tokens, up to {s.max_suggestions} suggestions",
        f"Limits: {per(s.max_per_turn, 'turn')}, {per(s.max_per_hour, 'hour')} per sender "
        f"({limits.used_this_hour(sender)} used this hour), {per(s.max_per_session, 'session')}",
        f"  allowed users: {len(s.allowed_users) or 'anyone'}; gate platforms: {', '.join(s.platforms) or 'all'}",
        _gate_line(s.gate),
    ]
    lines += [f"Problem: {p}" for p in s.problems]
    return "\n".join(lines)


def handle_slash(raw_args: str, session_id: str = "", platform: str = "", source: Any = None,  # noqa: ARG001
                 **_: Any) -> str:
    question = (raw_args or "").strip()
    sender = str(getattr(source, "user_id", "") or "") or history.sender(session_id)
    if question in ("help", "-h", "--help"):
        return USAGE
    if question in ("status", "config"):
        return status(session_id, sender)
    denied = limits.permit(session_id or history.last_session(), config.load())
    if denied:
        return f"advisor: {denied}"
    try:
        r = advisor.consult(question, history.recall(session_id or None), purpose="slash")
    except Exception as exc:  # noqa: BLE001 - shown to the user instead of a traceback
        return f"advisor unavailable: {exc}"
    return f"🧭 Advisor ({r['advisor_model']}, {r['latency_ms']} ms)\n\n{r['advice']}"
