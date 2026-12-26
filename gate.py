"""The optional decision gate on each user message (``gate.mode``: off, nudge or auto).

Where it asks, first match wins:
  1. ``gate.base_url``: an OpenAI-compatible endpoint, called directly at
     ``/chat/completions`` with ``gate.model`` and the key in ``$gate.api_key_env``.
     ``gate.extra_body`` adds server-specific request fields; ``gate.ca_file`` names a CA
     bundle to verify the server with.
  2. ``gate.provider`` / ``gate.model``: through Hermes (``auxiliary.advisor_gate``).
  3. neither: the gate is unconfigured and does nothing.

The decision model answers YES or NO. ``binary`` reads the first YES or NO; ``logprob`` reads
P(yes) / (P(yes) + P(no)) from the first token's top logprobs and compares it with
``gate.threshold``. Every failure fails open: the turn goes ahead untouched.

``nudge`` adds a one-line note telling the executor to call the advisor tool, and spends no
rate-limit slot. ``auto`` consults the advisor first and adds its advice to this turn's user
message, unless the advice is ``No suggestions.``.
"""

from __future__ import annotations

import json
import logging
import math
import re
import ssl
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Any

from . import advisor, config, history, limits, llm

logger = logging.getLogger(__name__)

GATE_SYSTEM = (
    "You decide whether a message to an AI assistant needs a senior second opinion before the assistant "
    "acts: hard reasoning, ambiguous requirements, architecture, a debugging dead-end, a detailed answer "
    "that needs deep world knowledge, or an irreversible or high-stakes action. Answer YES or NO only."
)
NUDGE = ("[advisor] This message looks hard, high-stakes or knowledge-heavy. Call the `advisor` tool with your "
         "question and your draft plan or answer before answering or acting.")
AUTO_QUESTION = ("How should I handle the user's latest message? Advise before I act on it. If answering it "
                 "needs deep world knowledge, name the facts and pitfalls my answer must get right.")
AUTO_HEADER = ("[Advisor guidance for this message, escalated automatically by the decision gate; the user did "
               "not write this. From {model}.]")
HOOK_MARGIN_S = 2.0       # left of plugins.hook_callback_timeout after the auto consult
MIN_CONSULT_S = 3.0       # below this the auto consult is skipped rather than started

# The request fields the plugin decides, whether or not it sends them: gate.extra_body never sets these.
OWN_FIELDS = frozenset({"messages", "model", "max_tokens", "temperature", "logprobs", "top_logprobs"})

_ANSWER = re.compile(r"\b(YES|NO)\b", re.IGNORECASE)
_warned: set[str] = set()
_warn_lock = threading.Lock()


@dataclass(frozen=True)
class Decision:
    escalate: bool
    score: float | None = None  # P(yes) in logprob mode
    via: str = ""


class GateError(RuntimeError):
    pass


def _warn_once(key: str, message: str, *args: object) -> None:
    with _warn_lock:
        if key in _warned:
            return
        _warned.add(key)
    logger.info(message, *args)


def parse_binary(text: str) -> bool:
    """True for YES; NO, anything else or nothing counts as no."""
    match = _ANSWER.search(advisor.strip_reasoning(text or ""))
    return match is not None and match.group(1).upper() == "YES"


def p_yes(top_logprobs: object) -> float | None:
    """P(yes) / (P(yes) + P(no)) from the first token's top logprobs, or None."""
    yes = no = 0.0
    if not isinstance(top_logprobs, list):
        return None
    for entry in top_logprobs:
        if not isinstance(entry, dict):
            continue
        word = str(entry.get("token", "")).strip().strip(".!").upper()
        logprob = entry.get("logprob")
        if not isinstance(logprob, int | float) or isinstance(logprob, bool):
            continue
        try:
            prob = math.exp(float(logprob))
        except OverflowError:
            continue
        if word == "YES":
            yes += prob
        elif word == "NO":
            no += prob
    return yes / (yes + no) if yes + no > 0 else None


def _post_json(url: str, body: dict[str, Any], key: str, timeout: float, ca_file: str = "") -> dict[str, Any]:
    """POST JSON with the standard library. The key goes in an unredirected header, so a
    redirect never carries it to another host. ``ca_file`` replaces the system's CAs."""
    if not url.lower().startswith(("http://", "https://")):
        msg = "gate.base_url must be an http(s) URL"
        raise GateError(msg)
    request = urllib.request.Request(  # noqa: S310 - the scheme is checked above
        url, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Accept": "application/json"})
    if key:
        request.add_unredirected_header("Authorization", f"Bearer {key}")
    # Without a context, urlopen verifies against the system's CAs.
    tls: dict[str, Any] = {"context": ssl.create_default_context(cafile=ca_file)} if ca_file else {}
    with urllib.request.urlopen(request, timeout=timeout, **tls) as response:  # noqa: S310
        data = json.loads(response.read(1_000_000))
    if not isinstance(data, dict):
        msg = "gate endpoint returned non-object JSON"
        raise GateError(msg)
    return data


def _ask_endpoint(messages: list[dict[str, str]], g: config.GateSettings, timeout: float) -> Decision:
    key = ""
    if g.api_key_env:
        key = llm.secret(g.api_key_env)
        if not key:
            msg = f"${g.api_key_env} is not set"
            raise GateError(msg)
    body: dict[str, Any] = {k: v for k, v in g.extra_body.items() if k not in OWN_FIELDS}
    body |= {"messages": messages, "max_tokens": 256 if g.reasoning else 8, "temperature": 0}
    if g.model:
        body["model"] = g.model
    if g.score_mode == "logprob":
        body |= {"logprobs": True, "top_logprobs": 5}
    data = _post_json(f"{g.base_url}/chat/completions", body, key, timeout, g.ca_file)
    choice = (data.get("choices") or [{}])[0]
    if not isinstance(choice, dict):
        msg = "gate endpoint returned no choices"
        raise GateError(msg)
    text = str((choice.get("message") or {}).get("content") or "")
    if g.score_mode == "logprob":
        content = (choice.get("logprobs") or {}).get("content") if isinstance(choice.get("logprobs"), dict) else None
        first = content[0] if isinstance(content, list) and content and isinstance(content[0], dict) else {}
        score = p_yes(first.get("top_logprobs"))
        if score is not None:
            return Decision(score >= g.threshold, score, "logprob")
        _warn_once("logprobs-missing", "advisor: gate endpoint returned no usable logprobs; using binary scoring")
    return Decision(parse_binary(text), None, "binary")


def _ask_hermes(messages: list[dict[str, str]], g: config.GateSettings, timeout: float) -> Decision:
    if g.score_mode == "logprob":
        _warn_once("logprobs-hermes", "advisor: logprob scoring needs gate.base_url; using binary scoring")
    reply = llm.complete(messages, task=config.GATE_TASK, provider=g.provider, model=g.model,
                         max_tokens=256 if g.reasoning else 8, timeout=timeout, temperature=0.0, purpose="gate")
    return Decision(parse_binary(reply.text), None, "binary")


def decide(text: str, g: config.GateSettings, *, timeout: float | None = None) -> Decision | None:
    """The gate's decision, or None when it is unconfigured or failed (fail open)."""
    if not g.target:
        return None
    messages = [{"role": "system", "content": GATE_SYSTEM},
                {"role": "user", "content": llm.redact(text[-g.max_input_chars:])}]
    try:
        if g.target == "endpoint":
            return _ask_endpoint(messages, g, timeout or g.timeout_s)
        return _ask_hermes(messages, g, timeout or g.timeout_s)
    except Exception as exc:  # noqa: BLE001 - fail open on anything: SDK timeouts are not OSError
        logger.debug("advisor: gate failed open: %s: %s", type(exc).__name__, exc)
        return None


def on_pre_llm_call(*, session_id: str = "", user_message: object = None,  # noqa: PLR0913 - Hermes' payload
                    conversation_history: object = None, platform: str = "", sender_id: str = "", model: str = "",
                    turn_id: str = "", **_: object) -> dict[str, str] | None:
    """Capture the turn's history, then run the gate if it is on. Never raises."""
    started = time.monotonic()
    sid = str(session_id or "")
    messages = conversation_history if isinstance(conversation_history, list) else []
    history.begin_turn(sid, messages, sender=str(sender_id or ""), platform=str(platform or ""),
                       model=str(model or ""), turn_id=str(turn_id or ""))
    try:
        return _gate(sid, history.text(user_message).strip(), str(platform or ""), str(model or ""), started)
    except Exception:
        logger.warning("advisor: gate error; turn continues untouched", exc_info=True)
        return None


def _skip(s: config.Settings, session_id: str, text: str, platform: str, session_model: str) -> str:
    """Why the gate does not run for this message, or "" when it does."""
    g = s.gate
    if g.mode == "off" or not g.target:
        return "off or unconfigured"
    if not limits.gate_platform_allowed(platform, s):
        return f"platform {platform or '?'} not in platforms"
    if len(text) < g.min_message_chars:
        return "short message"
    if not limits.user_allowed(history.sender(session_id), s):
        return "sender not in allowed_users"
    try:
        advisor.check_ready(s, session_model)
    except advisor.NotConfiguredError as exc:
        _warn_once(f"gate-noadvisor-{exc}", "advisor: gate skipped: %s", exc)
        return str(exc)
    return ""


def _gate(session_id: str, text: str, platform: str, session_model: str, started: float) -> dict[str, str] | None:
    s = config.load()
    if _skip(s, session_id, text, platform, session_model):
        return None
    gate_timeout = s.gate.timeout_s
    if s.hook_timeout_s:
        gate_timeout = min(gate_timeout, max(s.hook_timeout_s - HOOK_MARGIN_S, 0.5))
    asked = time.monotonic()
    decision = decide(text, s.gate, timeout=gate_timeout)
    if decision is None:
        return None
    elapsed_ms = round((time.monotonic() - asked) * 1000)
    score = f" p={decision.score:.2f}" if decision.score is not None else ""
    summary = f"{s.gate.target} {decision.via}{score} threshold={s.gate.threshold:g} {elapsed_ms} ms"
    if not decision.escalate:
        _log_decision(summary, "pass")
        return None
    if s.gate.mode == "nudge":
        # No permit(): the advisor tool checks the caps itself, so a nudge must not spend a slot.
        _log_decision(summary, "nudge")
        return {"context": NUDGE}
    return _auto(s, session_id, summary, started)


def _log_decision(summary: str, outcome: str) -> None:
    """The one INFO line each decision gets. Never any message text."""
    logger.info("advisor: gate %s -> %s", summary, outcome)


def _auto(s: config.Settings, session_id: str, summary: str, started: float) -> dict[str, str] | None:
    # Hermes abandons a pre_llm_call callback that runs past plugins.hook_callback_timeout, then
    # skips the callback, for every session, for a back-off window: the history capture too. So
    # the whole auto consult, retry included, must end before that limit.
    deadline = started + s.hook_timeout_s - HOOK_MARGIN_S if s.hook_timeout_s else None
    left = s.timeout_s if deadline is None else min(s.timeout_s, deadline - time.monotonic())
    if left < MIN_CONSULT_S:
        _log_decision(summary, "pass (escalated, but too little of plugins.hook_callback_timeout is left for auto)")
        return None
    denied = limits.permit(session_id, s, path="auto")
    if denied:
        _log_decision(summary, f"pass (escalated, but {denied})")
        return None
    _log_decision(summary, f"auto (up to {left:.0f} s)")
    try:
        result = advisor.consult(session_id, AUTO_QUESTION, stage="plan", purpose="auto", s=s, deadline=deadline)
    except Exception as exc:  # noqa: BLE001 - fail open
        logger.warning("advisor: auto consult failed: %s", exc)
        return None
    if advisor.is_no_advice(result["advice"]):
        return None
    return {"context": f"{AUTO_HEADER.format(model=result['advisor_model'])}\n{result['advice']}"}
