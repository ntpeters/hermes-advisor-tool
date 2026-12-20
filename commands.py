"""The /advisor slash command: plain text replies, usable from every Hermes surface."""

from __future__ import annotations

from collections.abc import Mapping
from urllib.parse import urlsplit

from . import advisor, config, history, limits, llm

USAGE = (
    "Usage:\n"
    "  /advisor <question>          ask the advisor about this conversation\n"
    "  /advisor status              show the configuration and usage\n"
    "  /advisor brief [question]    show the brief the advisor would read, without calling it"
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


def _gate_lines(s: config.Settings) -> list[str]:
    g = s.gate
    if g.mode == "off":
        return ["Gate: off"]
    if g.target == "endpoint":
        target = f"endpoint {endpoint_label(g.base_url)}, model {g.model or '(server default)'}"
    elif g.target == "hermes":
        target = f"Hermes {g.provider or 'main provider'}/{g.model or 'main model'} (auxiliary.{config.GATE_TASK})"
    else:
        return [f"Gate: {g.mode}, but not configured (set gate.base_url, or gate.provider / gate.model); inactive"]
    scoring = f"logprob, threshold {g.threshold:g}" if g.score_mode == "logprob" else "binary"
    line = f"Gate: {g.mode} via {target}; {scoring}; skips messages under {g.min_message_chars} chars"
    if g.api_key_env:
        line += f"; key from ${g.api_key_env} ({'set' if llm.secret(g.api_key_env) else 'NOT set'})"
    lines = [line]
    if g.target == "hermes":
        if g.score_mode == "logprob":
            lines.append("  logprob scoring needs gate.base_url; binary is used")
        missing = llm.missing_grants(g.provider, g.model)
        if missing:
            lines.append(f"  gate provider/model need {', '.join(missing)}: NOT granted, so the gate fails open")
    if g.mode == "auto" and s.hook_timeout_s and s.hook_timeout_s - 2 < s.timeout_s:
        lines.append(f"  auto consults are cut to about {max(s.hook_timeout_s - 2, 0):g} s by "
                     f"plugins.hook_callback_timeout ({s.hook_timeout_s:g} s); raise it for a slow advisor")
    return lines


def _grant_lines(s: config.Settings) -> list[str]:
    lines = []
    for cap, setting in ((llm.PROVIDER_GRANT, s.provider), (llm.MODEL_GRANT, s.model)):
        if setting:
            granted = llm.has_capability(cap)
            state = "granted" if granted else ("NOT granted" if granted is False else "unknown on this Hermes")
            lines.append(f"  capability {cap}: {state}")
    if not llm.has_task(config.ADVISOR_TASK):
        lines.append(f"  auxiliary.{config.ADVISOR_TASK} slot not registered: plugin settings or the main route apply")
    return lines


def _per(n: int, unit: str) -> str:
    return f"{n} per {unit}" if n else f"unlimited per {unit}"


def status(session_id: str = "", sender: str = "") -> str:
    s = config.load()
    model = s.effective_model or "(not configured)"
    reason = config.not_configured_reason(s, history.model(session_id))
    route = "plugin settings" if s.model else f"auxiliary.{config.ADVISOR_TASK}"
    effort = s.reasoning_effort or "none"
    lines = [
        f"Advisor: {model} ({route}); {reason or 'ready'}",
        (f"  reasoning effort {effort}, max tokens {s.max_tokens}, timeout {s.timeout_s:g} s, "
         f"brief budget {s.context_budget_tokens} tokens, up to {s.max_suggestions} suggestions"),
        *_grant_lines(s),
        (f"Limits: {_per(s.max_per_turn, 'turn')}, {_per(s.max_per_hour, 'hour')} per sender "
         f"({limits.used_this_hour(sender)} used this hour), {_per(s.max_per_session, 'session')}"),
        f"  allowed users: {len(s.allowed_users) or 'anyone'}; gate platforms: {', '.join(s.platforms) or 'all'}",
        *_gate_lines(s),
    ]
    st = advisor.STATS
    if st.calls:
        lines.append(f"Calls since load: {st.calls} ({st.failures} failed, {st.nonconforming} non-conforming replies)"
                     + (f"; last {st.last_latency_ms} ms, brief {st.last_brief_tokens} tokens"
                        if st.last_latency_ms is not None else ""))
    else:
        lines.append("Calls since load: none")
    lines += [f"Problem: {p}" for p in s.problems]
    return "\n".join(lines)


def handle_slash(raw_args: str, *, session_id: str = "", source: object = None, **_: object) -> str:
    """/advisor. Hermes passes the calling session's id and, from the gateway, its source."""
    question = (raw_args or "").strip()
    sender = source_user(source) or history.sender(session_id)
    if question in ("help", "-h", "--help"):
        return USAGE
    if question in ("status", "config"):
        return llm.redact(status(session_id, sender))
    if question == "brief" or question.startswith("brief "):
        # The brief quotes tool output and the working directory: the same people as the advisor.
        if not limits.user_allowed(sender, config.load()):
            return "advisor: advisor is restricted to allowed users"
        return show_brief(session_id, question[len("brief"):].strip())
    return ask(session_id, question, sender)


def source_user(source: object) -> str:
    """The sender's id from the gateway's source: an object in process, possibly a mapping when
    the plugin runs in Hermes' plugin host."""
    value = source.get("user_id") if isinstance(source, Mapping) else getattr(source, "user_id", None)
    return str(value or "")


def ask(session_id: str, question: str, sender: str) -> str:
    s = config.load()
    try:
        advisor.check_ready(s, history.model(session_id))
    except advisor.NotConfiguredError as exc:
        return f"advisor not available: {exc}"
    denied = limits.permit(session_id, s, path="command", sender=sender)
    if denied:
        return f"advisor: {denied}"
    try:
        r = advisor.consult(session_id, question, purpose="slash", s=s)
    except Exception as exc:  # noqa: BLE001 - shown to the user instead of a traceback
        return f"advisor unavailable: {exc}"
    return f"🧭 Advisor ({r['advisor_model']}, {r['latency_ms']} ms)\n\n{r['advice']}"


def show_brief(session_id: str, question: str) -> str:
    s = config.load()
    state = history.snapshot(session_id)
    b = advisor.make_brief(state, question, s=s)
    kind = "compacted" if b.compacted else "whole conversation"
    known = "" if state else " No conversation is recorded for this session yet."
    return (f"Brief: {b.tokens} of {b.budget} tokens, {kind}. Nothing was sent to the advisor.{known}\n\n"
            f"{b.text}")
