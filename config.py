"""Plugin settings: ``plugins.entries.hermes-advisor-tool.settings`` over defaults.

Read on every call so edits to ``config.yaml`` apply without a restart. Never raises: a
value of the wrong type or out of range falls back to its default, and the problem is
reported by ``/advisor status``.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import re
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)

PLUGIN_ID = "hermes-advisor-tool"
# The auxiliary task slots the plugin registers (llm.register_tasks); configurable as
# ``auxiliary.<key>`` in config.yaml, the `hermes model` picker and Desktop.
ADVISOR_TASK = "advisor"
GATE_TASK = "advisor_gate"

GATE_MODES = ("off", "nudge", "auto")
SCORE_MODES = ("binary", "logprob")
REASONING_EFFORTS = ("", "none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")
_ENV_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
# Hermes' plugins.hook_callback_timeout default: pre_llm_call callbacks running longer are abandoned.
HOOK_TIMEOUT_DEFAULT_S = 30.0
# What the gate escalates: one sentence of its prompt (gate.py), after the question itself.
GATE_CRITERIA = (
    "That means hard reasoning, ambiguous requirements, architecture, a debugging dead-end, a detailed answer "
    "that needs deep world knowledge, or an irreversible or high-stakes action."
)
CRITERIA_LIMIT_CHARS = 1000


@dataclass(frozen=True)
class GateSettings:
    mode: str = "off"
    base_url: str = ""
    api_key_env: str = ""
    provider: str = ""
    model: str = ""
    score_mode: str = "binary"
    threshold: float = 0.7
    min_message_chars: int = 25
    max_input_chars: int = 6000
    timeout_s: float = 4.0
    reasoning: bool = False
    criteria: str = GATE_CRITERIA
    # Endpoint route only.
    extra_body: Mapping[str, Any] = field(default_factory=dict, hash=False)  # a dict has no hash
    ca_file: str = ""

    @property
    def target(self) -> str:
        """``endpoint`` (gate.base_url), ``hermes`` (gate.provider/model through Hermes) or ``""``."""
        if self.base_url:
            return "endpoint"
        if self.provider or self.model:
            return "hermes"
        return ""


@dataclass(frozen=True)
class AuxRoute:
    """What ``auxiliary.<task>`` in Hermes' config sets for one of the plugin's task slots."""

    provider: str = ""
    model: str = ""
    base_url: str = ""

    @property
    def configured(self) -> bool:
        return bool(self.model or self.base_url or (self.provider and self.provider != "auto"))


@dataclass(frozen=True)
class Settings:
    enabled: bool = True
    model: str = ""
    provider: str = ""
    reasoning_effort: str = "high"
    max_tokens: int = 2048
    timeout_s: float = 180.0
    context_budget_tokens: int = 12000
    max_suggestions: int = 5
    max_per_turn: int = 3
    max_per_hour: int = 20
    max_per_session: int = 0
    platforms: tuple[str, ...] = ()
    allowed_users: tuple[str, ...] = ()
    gate: GateSettings = field(default_factory=GateSettings)
    debug: bool = False
    # From Hermes' own config, not the plugin's.
    hook_timeout_s: float = HOOK_TIMEOUT_DEFAULT_S
    main_model: str = ""
    advisor_route: AuxRoute = field(default_factory=AuxRoute)
    # Invalid values and legacy keys found while reading, for /advisor status.
    problems: tuple[str, ...] = ()

    @property
    def effective_model(self) -> str:
        return self.model or self.advisor_route.model


DEFAULTS = Settings()
GATE_DEFAULTS = GateSettings()

# Upstream v0.1.x's flat keys and where they now live. transcript_chars was characters;
# context_budget_tokens is tokens at about 4 characters each.
LEGACY_KEYS: dict[str, str] = {
    "mode": "gate.mode",
    "threshold": "gate.threshold",
    "min_message_chars": "gate.min_message_chars",
    "transcript_chars": "context_budget_tokens",
    "timeout": "timeout_s",
}

_warned_legacy: set[str] = set()
_warn_lock = threading.Lock()


class _Reader:
    """Typed reads from one mapping, collecting a problem line for each bad value."""

    def __init__(self, data: Mapping[str, Any], prefix: str = "") -> None:
        self.data = data
        self.prefix = prefix
        self.problems: list[str] = []

    def _bad(self, key: str, value: object, expected: str, default: T) -> T:
        self.problems.append(f"{self.prefix}{key}: expected {expected}, got {value!r}; using {default!r}")
        return default

    def text(self, key: str, default: str, choices: tuple[str, ...] | None = None) -> str:
        value = self.data.get(key, default)
        if value is None:
            return default
        if not isinstance(value, str | int | float) or isinstance(value, bool):
            return str(self._bad(key, value, "a string", default))
        result = str(value).strip()
        if choices is not None:
            result = result.lower()
            if result not in choices:
                return str(self._bad(key, value, " | ".join(c or '""' for c in choices), default))
        return result

    def flag(self, key: str, *, default: bool) -> bool:
        value = self.data.get(key, default)
        if isinstance(value, bool):
            return value
        if isinstance(value, str) and value.strip().lower() in ("true", "yes", "on", "1", "false", "no", "off", "0"):
            return value.strip().lower() in ("true", "yes", "on", "1")
        return bool(self._bad(key, value, "true or false", default))

    def number(self, key: str, default: float, low: float, high: float = math.inf) -> float:
        value = self.data.get(key, default)
        if isinstance(value, bool) or not isinstance(value, int | float | str):
            return float(self._bad(key, value, "a number", default))
        try:
            result = float(value)
        except ValueError:
            return float(self._bad(key, value, "a number", default))
        if not math.isfinite(result) or not low <= result <= high:
            span = f"{low:g} or more" if high == math.inf else f"{low:g} to {high:g}"
            return float(self._bad(key, value, span, default))
        return result

    def integer(self, key: str, default: int, low: int, high: float = math.inf) -> int:
        result = self.number(key, default, low, high)
        if result != int(result):
            return int(self._bad(key, self.data.get(key), "a whole number", default))
        return int(result)

    def names(self, key: str) -> tuple[str, ...]:
        value = self.data.get(key, [])
        if value is None:
            return ()
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list | tuple):
            return tuple(self._bad(key, value, "a list", ()))
        return tuple(str(v).strip() for v in value if str(v).strip())

    def fields(self, key: str) -> dict[str, Any]:
        value = self.data.get(key)
        if value is None:
            return {}
        if not isinstance(value, Mapping) or not all(isinstance(k, str) for k in value):
            # Request fields can hold credentials: never echo them.
            self.problems.append(f"{self.prefix}{key}: expected a mapping with string keys; value not shown")
            return {}
        return dict(value)

    def sentence(self, key: str, default: str, limit: int) -> str:
        value = self.data.get(key)
        if value is None:
            return default
        if isinstance(value, str) and 0 < len(value.strip()) < limit:
            return value.strip()
        got = f"{len(value.strip())} characters" if isinstance(value, str) else type(value).__name__
        self.problems.append(f"{self.prefix}{key}: expected a non-empty string under {limit:,} characters, "
                             f"got {got}; using the default")
        return default

    def readable_file(self, key: str) -> str:
        path = self.text(key, "")
        if not path:
            return ""
        try:
            if Path(path).is_file():
                with Path(path).open("rb"):
                    return path
        except (OSError, ValueError):  # unreadable, or not a path at all (a null byte)
            pass
        return self._bad(key, path, "a readable file", "")


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _plugin_entry(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    return _mapping(_mapping(_mapping(raw.get("plugins")).get("entries")).get(PLUGIN_ID))


def _merged_settings(entry: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The plugin's settings and its ``gate`` block, with legacy keys folded in.

    Precedence: ``settings.<key>``, then the legacy ``config.<key>`` subtree that
    ``ctx.get_config`` also reads, then upstream's flat ``<key>`` next to them.
    """
    flat = {k: v for k, v in entry.items() if k not in ("settings", "config", "llm", "enabled")}
    merged: dict[str, Any] = {**flat, **_mapping(entry.get("config")), **_mapping(entry.get("settings"))}
    gate = dict(_mapping(merged.get("gate")))
    for old, new in LEGACY_KEYS.items():
        if old not in merged:
            continue
        value = merged.pop(old)
        target, key = (gate, new.split(".", 1)[1]) if new.startswith("gate.") else (merged, new)
        if old == "transcript_chars":
            try:
                value = max(1, int(float(value)) // 4)
            except (TypeError, ValueError):
                continue
        if key not in target:
            target[key] = value
            _warn_legacy_once(old, new)
    return merged, gate


def _warn_legacy_once(old: str, new: str) -> None:
    with _warn_lock:
        if old in _warned_legacy:
            return
        _warned_legacy.add(old)
    logger.warning("advisor: setting %r is deprecated; use %r under plugins.entries.%s.settings", old, new, PLUGIN_ID)


def _legacy_notes(entry: Mapping[str, Any]) -> list[str]:
    seen = {**{k: v for k, v in entry.items() if k != "settings"}, **_mapping(entry.get("settings"))}
    return [f"{old} is deprecated: use {new}" for old, new in LEGACY_KEYS.items() if old in seen]


def _hook_timeout(raw: Mapping[str, Any]) -> float:
    value = _mapping(raw.get("plugins")).get("hook_callback_timeout")
    try:
        timeout = float(value) if value is not None else HOOK_TIMEOUT_DEFAULT_S
    except (TypeError, ValueError):
        return HOOK_TIMEOUT_DEFAULT_S
    return 0.0 if timeout <= 0 else min(timeout, 600.0)  # Hermes' own clamp; <= 0 disables the limit


def _main_model(raw: Mapping[str, Any]) -> str:
    model = raw.get("model")
    if isinstance(model, str):
        return model.strip()
    return str(_mapping(model).get("default") or "").strip()


def _aux_route(raw: Mapping[str, Any], task: str) -> AuxRoute:
    block = _mapping(_mapping(raw.get("auxiliary")).get(task))
    return AuxRoute(
        provider=str(block.get("provider") or "").strip(),
        model=str(block.get("model") or "").strip(),
        base_url=str(block.get("base_url") or "").strip(),
    )


def from_mapping(raw: Mapping[str, Any]) -> Settings:
    """Settings from a whole Hermes config mapping. Never raises."""
    entry = _plugin_entry(raw)
    merged, gate_raw = _merged_settings(entry)
    r = _Reader(merged)
    g = _Reader(gate_raw, "gate.")
    d, gd = DEFAULTS, GATE_DEFAULTS
    gate = GateSettings(
        mode=g.text("mode", gd.mode, GATE_MODES),
        base_url=g.text("base_url", gd.base_url).rstrip("/"),
        api_key_env=g.text("api_key_env", gd.api_key_env),
        provider=g.text("provider", gd.provider),
        model=g.text("model", gd.model),
        score_mode=g.text("score_mode", gd.score_mode, SCORE_MODES),
        threshold=g.number("threshold", gd.threshold, 0.0, 1.0),
        min_message_chars=g.integer("min_message_chars", gd.min_message_chars, 0),
        max_input_chars=g.integer("max_input_chars", gd.max_input_chars, 1),
        timeout_s=g.number("timeout_s", gd.timeout_s, 0.1, 600.0),
        reasoning=g.flag("reasoning", default=gd.reasoning),
        criteria=g.sentence("criteria", gd.criteria, CRITERIA_LIMIT_CHARS),
        extra_body=g.fields("extra_body"),
        ca_file=g.readable_file("ca_file"),
    )
    if gate.api_key_env and not _ENV_NAME.match(gate.api_key_env):
        # Likely the key itself pasted in place of its variable's name: never echo it.
        g.problems.append("gate.api_key_env: expected the name of an environment variable; value not shown")
        gate = dataclasses.replace(gate, api_key_env="")
    if not isinstance(merged.get("gate", {}), Mapping):
        r.problems.append("gate: expected a mapping of gate.* settings; using the defaults")
    return Settings(
        enabled=r.flag("enabled", default=d.enabled),
        model=r.text("model", d.model),
        provider=r.text("provider", d.provider),
        reasoning_effort=r.text("reasoning_effort", d.reasoning_effort, REASONING_EFFORTS),
        max_tokens=r.integer("max_tokens", d.max_tokens, 1),
        timeout_s=r.number("timeout_s", d.timeout_s, 1.0, 3600.0),
        context_budget_tokens=r.integer("context_budget_tokens", d.context_budget_tokens, 500),
        max_suggestions=r.integer("max_suggestions", d.max_suggestions, 1, 20),
        max_per_turn=r.integer("max_per_turn", d.max_per_turn, 0),
        max_per_hour=r.integer("max_per_hour", d.max_per_hour, 0),
        max_per_session=r.integer("max_per_session", d.max_per_session, 0),
        platforms=tuple(p.lower() for p in r.names("platforms")),
        allowed_users=r.names("allowed_users"),
        gate=gate,
        debug=r.flag("debug", default=d.debug),
        hook_timeout_s=_hook_timeout(raw),
        main_model=_main_model(raw),
        advisor_route=_aux_route(raw, ADVISOR_TASK),
        problems=tuple(r.problems + g.problems + _legacy_notes(entry)),
    )


def _read_hermes_config() -> Mapping[str, Any]:
    from hermes_cli.config import load_config_readonly  # noqa: PLC0415 - public plugin API, host only

    return _mapping(load_config_readonly())


# Tests replace this with a function returning a config mapping.
config_source: Callable[[], Mapping[str, Any]] = _read_hermes_config


def load() -> Settings:
    """Current settings; defaults when the config can't be read."""
    try:
        raw = config_source()
    except Exception:  # a config IO failure must not break a turn
        logger.debug("advisor: config read failed; using defaults", exc_info=True)
        return DEFAULTS
    return from_mapping(raw)


def not_configured_reason(s: Settings, session_model: str = "") -> str:
    """Why the advisor can't be consulted with these settings, or ``""`` when it can."""
    if not s.enabled:
        return "advisor is disabled (enabled: false)"
    model = s.effective_model
    if not model and not s.advisor_route.configured:
        return (f"no advisor model is configured: set plugins.entries.{PLUGIN_ID}.settings.model, "
                f"or auxiliary.{ADVISOR_TASK} in config.yaml")
    main = (session_model or s.main_model).strip()
    if model and main and model.lower() == main.lower():
        return f"the advisor model {model!r} is the main model; configure a different, stronger one"
    return ""
