"""Adapter over the Hermes host: the only module that imports Hermes.

LLM calls prefer the public plugin API, ``ctx.llm.complete``, routed through the plugin's
own auxiliary task slots (``auxiliary.advisor`` and ``auxiliary.advisor_gate``), which carry
the provider, model, endpoint and reasoning effort without any capability grant. A
``provider`` or ``model`` from the plugin's settings rides on top as an override, which
Hermes allows only with the ``llm.provider_override`` / ``llm.model_override`` grants.

Hosts without ``ctx.llm`` fall back to ``agent.auxiliary_client.call_llm``, which upstream
used and which is internal to Hermes, so it is imported only on that path.
"""

from __future__ import annotations

import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import config

logger = logging.getLogger(__name__)

PROVIDER_GRANT = "llm.provider_override"
MODEL_GRANT = "llm.model_override"

_ctx: Any = None
_tasks: set[str] = set()
_lock = threading.Lock()


class LlmError(RuntimeError):
    """An LLM call could not be made or returned nothing usable."""


@dataclass(frozen=True)
class Reply:
    text: str
    model: str
    provider: str = ""


def bind(ctx: Any) -> None:
    global _ctx  # noqa: PLW0603 - one host context per loaded plugin
    with _lock:
        _ctx = ctx
        _tasks.clear()


def _effort_defaults(effort: str) -> dict[str, Any]:
    effort = effort.strip().lower()
    return {} if effort in ("", "none") else {"reasoning_effort": effort}


def register_tasks(ctx: Any, s: config.Settings) -> None:
    """Register the advisor and gate task slots. Values from the plugin's settings become the
    slots' defaults, read once at load; the operator's ``auxiliary.<task>`` block wins over them."""
    register = getattr(ctx, "register_auxiliary_task", None)
    if not callable(register):
        logger.info("advisor: this Hermes has no auxiliary task slots; using the main route")
        return
    gate_effort = {} if s.gate.reasoning else {"reasoning_effort": "none"}
    slots = (
        (config.ADVISOR_TASK, "Advisor", "The larger model the advisor plugin consults at decision points.",
         {"timeout": s.timeout_s, **_effort_defaults(s.reasoning_effort)}),
        (config.GATE_TASK, "Advisor gate", "Decides whether a user message needs the advisor (YES/NO).",
         {"timeout": s.gate.timeout_s, **gate_effort}),
    )
    for key, name, description, defaults in slots:
        try:
            register(key, display_name=name, description=description, defaults=defaults)
        except Exception as exc:  # noqa: BLE001 - a missing slot degrades to the main route
            logger.warning("advisor: could not register auxiliary task %r: %s", key, exc)
            continue
        with _lock:
            _tasks.add(key)


def has_task(key: str) -> bool:
    with _lock:
        return key in _tasks


def has_capability(capability: str) -> bool | None:
    """Whether the host granted ``capability``; None when this host can't say."""
    probe = getattr(_ctx, "has_capability", None)
    if not callable(probe):
        return None
    try:
        return bool(probe(capability))
    except Exception:  # noqa: BLE001 - an unreadable grant is reported as unknown
        logger.debug("advisor: capability probe failed for %s", capability, exc_info=True)
        return None


def missing_grants(provider: str, model: str) -> list[str]:
    """The override grants a call with this provider/model needs and the host has refused."""
    needed = ([PROVIDER_GRANT] if provider else []) + ([MODEL_GRANT] if model else [])
    return [cap for cap in needed if has_capability(cap) is False]


def complete(messages: list[dict[str, Any]], *, task: str, provider: str = "", model: str = "",  # noqa: PLR0913
             max_tokens: int, timeout: float, temperature: float | None = None,
             reasoning_effort: str = "", purpose: str = "") -> Reply:
    """One chat completion through the host. Raises LlmError; the text may be empty."""
    llm = getattr(_ctx, "llm", None) if _ctx is not None else None
    if llm is not None and callable(getattr(llm, "complete", None)):
        try:
            result = llm.complete(
                messages, task=task if has_task(task) else None, provider=provider or None,
                model=model or None, temperature=temperature, max_tokens=max_tokens, timeout=timeout,
                purpose=f"{config.PLUGIN_ID}.{purpose}" if purpose else config.PLUGIN_ID,
            )
        except PermissionError as exc:  # PluginLlmTrustError: an override the operator hasn't granted
            grants = ", ".join(missing_grants(provider, model)) or f"{PROVIDER_GRANT} / {MODEL_GRANT}"
            msg = f"Hermes refused the model override ({exc}); grant {grants} or configure auxiliary.{task}"
            raise LlmError(msg) from exc
        return Reply(str(getattr(result, "text", "") or ""), str(getattr(result, "model", "") or model),
                     str(getattr(result, "provider", "") or provider))
    return _complete_internal(messages, provider=provider, model=model, max_tokens=max_tokens, timeout=timeout,
                              temperature=temperature, reasoning_effort=reasoning_effort)


def _complete_internal(messages: list[dict[str, Any]], *, provider: str, model: str, max_tokens: int,  # noqa: PLR0913
                       timeout: float, temperature: float | None, reasoning_effort: str) -> Reply:
    try:
        from agent.auxiliary_client import call_llm  # noqa: PLC0415 - internal to Hermes: fallback only
    except ImportError as exc:
        msg = "this Hermes offers neither ctx.llm nor agent.auxiliary_client"
        raise LlmError(msg) from exc
    effort = reasoning_effort.strip().lower()
    reasoning = {"enabled": True, "effort": effort} if effort and effort != "none" else None
    resp = call_llm(provider=provider or None, model=model or None, messages=messages, temperature=temperature,
                    max_tokens=max_tokens, timeout=timeout, reasoning_config=reasoning)
    try:
        text = resp.choices[0].message.content or ""
    except (AttributeError, IndexError, TypeError):
        text = ""
    return Reply(str(text), str(getattr(resp, "model", "") or model), provider)


def redact(text: str) -> str:
    """Credentials replaced by Hermes' sentinel, for text that leaves the machine."""
    redact_text = getattr(_ctx, "redact_text", None)
    if not callable(redact_text):
        return text
    try:
        return str(redact_text(text, force=True))
    except Exception:  # noqa: BLE001 - redaction failing must not leak: withhold the text
        logger.warning("advisor: redaction failed; withholding the text", exc_info=True)
        return "[withheld: redaction failed]"


def secret(name: str) -> str:
    """The value of an environment variable, from the profile's scoped .env when Hermes has one."""
    if not name:
        return ""
    try:
        from agent.secret_scope import get_secret  # noqa: PLC0415 - public plugin API, host only

        value = get_secret(name)
    except Exception:  # noqa: BLE001 - outside Hermes, or no scope installed
        value = os.environ.get(name)
    return (value or "").strip()


def session_cwd() -> str:
    """The session's working directory (not the gateway's), or "" when unknown."""
    try:
        from agent.runtime_cwd import resolve_agent_cwd  # noqa: PLC0415 - public plugin API, host only

        return str(resolve_agent_cwd())
    except Exception:  # noqa: BLE001 - outside Hermes, or a deleted directory
        return ""


def data_dir() -> Path | None:
    """``<hermes home>/plugin-data/hermes-advisor-tool/``, created on use; None outside Hermes."""
    try:
        from plugins.plugin_storage import plugin_data_dir  # noqa: PLC0415 - public plugin API, host only

        return Path(plugin_data_dir(config.PLUGIN_ID))
    except Exception:  # noqa: BLE001
        logger.debug("advisor: no plugin data directory", exc_info=True)
        return None
