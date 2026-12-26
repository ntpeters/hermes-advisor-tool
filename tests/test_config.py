"""Settings: defaults, nested gate keys, validation that never raises, legacy keys."""

from __future__ import annotations

import dataclasses
import logging

from conftest import module

config = module("config")
commands = module("commands")


def _raw(settings=None, *, flat=None, root=None):
    entry = dict(flat or {})
    if settings is not None:
        entry["settings"] = settings
    return {**(root or {}), "plugins": {"entries": {config.PLUGIN_ID: entry}}}


def test_defaults_are_provider_neutral():
    s = config.from_mapping({})
    assert s == config.DEFAULTS
    assert s.model == "" and s.provider == "" and s.gate.mode == "off" and s.gate.target == ""
    assert (s.max_tokens, s.timeout_s, s.context_budget_tokens) == (2048, 180.0, 12000)
    assert (s.max_per_turn, s.max_per_hour, s.max_per_session, s.max_suggestions) == (3, 20, 0, 5)
    assert s.reasoning_effort == "high" and s.problems == ()


def test_reads_settings_and_nested_gate():
    s = config.from_mapping(_raw({
        "model": "example-model", "provider": "local", "max_per_turn": 1, "platforms": ["Telegram"],
        "allowed_users": [123, "abc"],
        "gate": {"mode": "NUDGE", "base_url": "http://localhost:8080/v1/", "model": "small",
                 "score_mode": "logprob", "threshold": 0.8, "reasoning": True},
    }))
    assert (s.model, s.provider, s.max_per_turn) == ("example-model", "local", 1)
    assert s.platforms == ("telegram",) and s.allowed_users == ("123", "abc")
    g = s.gate
    assert (g.mode, g.base_url, g.model, g.score_mode, g.threshold, g.reasoning) == (
        "nudge", "http://localhost:8080/v1", "small", "logprob", 0.8, True)
    assert g.target == "endpoint"
    assert config.from_mapping(_raw({"gate": {"provider": "local"}})).gate.target == "hermes"


def test_bad_values_fall_back_and_are_reported():
    s = config.from_mapping(_raw({
        "max_tokens": "lots", "timeout_s": -5, "max_suggestions": 99, "enabled": "maybe",
        "reasoning_effort": "extreme", "platforms": 7, "gate": {"mode": "always", "threshold": 2},
    }))
    d = config.DEFAULTS
    assert (s.max_tokens, s.timeout_s, s.max_suggestions, s.enabled) == (
        d.max_tokens, d.timeout_s, d.max_suggestions, d.enabled)
    assert s.reasoning_effort == "high" and s.platforms == ()
    assert s.gate.mode == "off" and s.gate.threshold == 0.7
    joined = "\n".join(s.problems)
    for key in ("max_tokens", "timeout_s", "max_suggestions", "enabled", "reasoning_effort", "platforms",
                "gate.mode", "gate.threshold"):
        assert key in joined


def test_never_raises_on_garbage():
    for raw in ({"plugins": "x"}, {"plugins": {"entries": {config.PLUGIN_ID: ["x"]}}},
                _raw({"gate": "on"}), _raw(None, flat={"settings": 5})):
        assert isinstance(config.from_mapping(raw), config.Settings)


def test_load_uses_defaults_when_config_unreadable(monkeypatch):
    def broken():
        msg = "disk gone"
        raise OSError(msg)

    monkeypatch.setattr(config, "config_source", broken)
    assert config.load() == config.DEFAULTS


def test_legacy_flat_keys_map_to_new_names(monkeypatch, caplog):
    monkeypatch.setattr(config, "_warned_legacy", set())
    raw = _raw(None, flat={"mode": "auto", "threshold": 0.9, "min_message_chars": 40,
                           "transcript_chars": 60000, "timeout": 90})
    with caplog.at_level(logging.WARNING):
        s = config.from_mapping(raw)
        config.from_mapping(raw)
    assert (s.gate.mode, s.gate.threshold, s.gate.min_message_chars) == ("auto", 0.9, 40)
    assert s.context_budget_tokens == 15000 and s.timeout_s == 90
    assert sum("deprecated" in r.getMessage() for r in caplog.records) == 5  # one line per key, once
    assert any("transcript_chars is deprecated" in p for p in s.problems)


def test_new_keys_win_over_legacy():
    s = config.from_mapping(_raw({"gate": {"mode": "nudge"}, "context_budget_tokens": 8000},
                                 flat={"mode": "auto", "transcript_chars": 60000}))
    assert s.gate.mode == "nudge" and s.context_budget_tokens == 8000


def test_hermes_values_are_read():
    s = config.from_mapping({"model": {"default": "main-model"}, "plugins": {"hook_callback_timeout": 12},
                             "auxiliary": {"advisor": {"provider": "custom", "base_url": "http://localhost:8080/v1",
                                                       "model": "example-model"}}})
    assert s.main_model == "main-model" and s.hook_timeout_s == 12
    assert s.advisor_route.configured and s.effective_model == "example-model"
    assert config.from_mapping({"model": "plain"}).main_model == "plain"
    assert config.from_mapping({"plugins": {"hook_callback_timeout": 0}}).hook_timeout_s == 0


def test_not_configured_reasons():
    d = config.DEFAULTS
    assert "no advisor model" in config.not_configured_reason(d)
    assert "disabled" in config.not_configured_reason(dataclasses.replace(d, enabled=False))
    big = dataclasses.replace(d, model="big-model")
    assert config.not_configured_reason(big, "small-model") == ""
    assert "main model" in config.not_configured_reason(big, "Big-Model")
    assert "main model" in config.not_configured_reason(dataclasses.replace(big, main_model="big-model"))
    via_aux = dataclasses.replace(d, advisor_route=config.AuxRoute(base_url="http://localhost:8080/v1"))
    assert config.not_configured_reason(via_aux) == ""


def test_status_never_prints_secrets_or_url_paths(monkeypatch):
    s = config.from_mapping(_raw({"model": "example-model", "gate": {
        "mode": "nudge", "base_url": "https://user:hunter2@gate.example:8443/v1?key=abc", "api_key_env": "GATE_KEY"}}))
    monkeypatch.setattr(config, "load", lambda: s)
    monkeypatch.setenv("GATE_KEY", "sk-secret-value")
    text = commands.status()
    assert "https://gate.example:8443" in text and "$GATE_KEY" in text
    for leaked in ("hunter2", "user:", "key=abc", "sk-secret-value", "/v1"):
        assert leaked not in text


def test_a_pasted_key_is_never_echoed(monkeypatch):
    s = config.from_mapping(_raw({"model": "example-model", "gate": {
        "mode": "nudge", "base_url": "http://localhost:8080/v1", "api_key_env": "sk-live-abc123 secret"}}))
    assert s.gate.api_key_env == ""
    assert any("api_key_env" in p for p in s.problems) and not any("sk-live" in p for p in s.problems)
    monkeypatch.setattr(config, "load", lambda: s)
    assert "sk-live" not in commands.status()


def test_gate_extra_body_must_be_a_mapping_with_string_keys():
    extra = {"reasoning_effort": "none", "cache_persist": False}
    s = config.from_mapping(_raw({"gate": {"extra_body": extra}}))
    assert s.gate.extra_body == extra and s.problems == ()
    for bad in ("sk-live-abc123", ["sk-live-abc123"], {1: "sk-live-abc123"}):
        s = config.from_mapping(_raw({"gate": {"extra_body": bad}}))
        assert s.gate.extra_body == {}
        [problem] = s.problems
        assert "gate.extra_body" in problem and "sk-live" not in problem


def test_gate_ca_file_must_be_a_readable_file(monkeypatch, tmp_path):
    ca = tmp_path / "ca.pem"
    ca.write_text("PEM")
    s = config.from_mapping(_raw({"gate": {"ca_file": str(ca)}}))
    assert s.gate.ca_file == str(ca) and s.problems == ()
    for bad in (str(tmp_path / "missing.pem"), str(tmp_path), "nul\0byte", ["x"]):
        s = config.from_mapping(_raw({"gate": {"ca_file": bad}}))
        assert s.gate.ca_file == ""
        [problem] = s.problems
        assert "gate.ca_file" in problem

    def denied(*_args, **_kw):
        raise PermissionError

    monkeypatch.setattr(config.Path, "open", denied)  # not chmod: root reads anything
    s = config.from_mapping(_raw({"gate": {"ca_file": str(ca)}}))
    assert s.gate.ca_file == "" and "gate.ca_file" in s.problems[0]


def test_gate_criteria_must_be_a_short_non_empty_string():
    for good in ("That means anything about money.", "x" * 999):
        s = config.from_mapping(_raw({"gate": {"criteria": f" {good}\n"}}))
        assert s.gate.criteria == good and s.problems == ()
    assert config.from_mapping(_raw({"gate": {"criteria": None}})) == config.DEFAULTS  # a blank key is unset
    for bad in ("", "  \n", "x" * 1000, 5, ["x"]):
        s = config.from_mapping(_raw({"gate": {"criteria": bad}}))
        assert s.gate.criteria == config.GATE_CRITERIA
        [problem] = s.problems
        assert "gate.criteria" in problem and "xxx" not in problem
