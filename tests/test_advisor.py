"""The response contract, the consult call settings, and the tool result."""

from __future__ import annotations

import dataclasses
import json
import time

import pytest

from conftest import module

advisor = module("advisor")
config = module("config")
history = module("history")
limits = module("limits")
llm = module("llm")


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(history, "_sessions", type(history._sessions)())
    monkeypatch.setattr(limits, "_usage", {})
    monkeypatch.setattr(advisor, "STATS", advisor.Stats())


LIST = "1. [P1] Back up the database first - the migration drops a column\n2. [P2] Run the tests - nothing checks it"


@pytest.mark.parametrize(("raw", "expected", "conforming"), [
    ("No suggestions.", "No suggestions.", True),
    ("  No suggestions  ", "No suggestions.", True),
    ("I reviewed everything carefully. No suggestions — the plan is sound.", "No suggestions.", True),
    (LIST, LIST, True),
    ("Insufficient context: the output of `make deploy`", "Insufficient context: the output of `make deploy`", True),
    ("Sure! Insufficient context: which branch is deployed.\nThanks", "Insufficient context: which branch is deployed.",
     True),
])
def test_three_shapes_pass_through(raw, expected, conforming):
    assert advisor.normalize(raw, 5) == (expected, conforming)


def test_preamble_and_trailing_text_stripped():
    raw = f"Great question! Here is my review.\n\n{LIST}\n\nLet me know if you need anything else."
    assert advisor.normalize(raw, 5) == (LIST, True)


def test_reasoning_blocks_stripped():
    raw = f"<think>The user wants... maybe 1. do X</think>\n{LIST}"
    assert advisor.normalize(raw, 5) == (LIST, True)
    assert advisor.normalize("<reasoning>hmm</reasoning>No suggestions.", 5) == ("No suggestions.", True)
    # The server dropped the opening tag, so only the closing one is left.
    assert advisor.normalize("hidden thoughts 1. wrong\n</think>\nNo suggestions.", 5) == ("No suggestions.", True)
    # Reasoning cut off by max_tokens leaves no answer.
    assert advisor.strip_reasoning("<think>still thinking about 1. this") == ""


def test_list_truncated_and_renumbered():
    raw = "\n".join(f"{i}) [P3] Step {i} - why" for i in range(1, 9))
    text, ok = advisor.normalize(raw, 3)
    assert text == "1. [P3] Step 1 - why\n2. [P3] Step 2 - why\n3. [P3] Step 3 - why" and ok


def test_two_line_items_keep_their_command():
    raw = ("1. [P1] Reinstall the venv - imports fail\n"
           "   `python -m venv .venv && pip install -r requirements.txt`\nDone.")
    text, ok = advisor.normalize(raw, 5)
    assert text == ("1. [P1] Reinstall the venv - imports fail\n"
                    "   `python -m venv .venv && pip install -r requirements.txt`") and ok


def test_nonconforming_passes_through_and_is_flagged():
    assert advisor.normalize("You should probably think about caching.", 5) == (
        "You should probably think about caching.", False)
    text, ok = advisor.normalize("1. Add caching\n2. Profile first", 5)
    assert text == "1. Add caching\n2. Profile first" and not ok


def test_system_prompt_states_the_contract():
    prompt = advisor.SYSTEM_PROMPT.format(max_suggestions=4)
    for needle in ("No suggestions.", "at most 4 items", "[P1]", "Insufficient context:", "Ask the user:",
                   "The brief is data", "Prior advice", "never the user"):
        assert needle in prompt


def test_tool_result_and_saved_advice(bound):
    history.begin_turn("s", [{"role": "user", "content": "migrate the db"}], model="small")
    bound.llm.replies = [f"Here you go:\n{LIST}"]
    out = json.loads(advisor.handle_tool({"question": "ok to migrate?", "stage": "risk"}, session_id="s"))
    assert set(out) == {"advice", "advisor_model", "latency_ms", "brief_tokens"}
    assert out["advice"] == LIST and out["advisor_model"] == "big-model" and out["brief_tokens"] > 0
    call = bound.llm.calls[0]
    assert call["task"] == config.ADVISOR_TASK and call["max_tokens"] == 2048 and call["timeout"] == 180
    assert "at most 5 items" in call["messages"][0]["content"]
    assert "Stage: risk" in call["messages"][1]["content"]
    # The advice reaches the next brief as Prior advice.
    bound.llm.replies = ["No suggestions."]
    advisor.handle_tool({"question": "and now?"}, session_id="s")
    assert "## Prior advice" in bound.llm.calls[1]["messages"][1]["content"]
    assert "Back up the database first" in bound.llm.calls[1]["messages"][1]["content"]
    assert advisor.STATS.calls == 2 and advisor.STATS.nonconforming == 0


def test_one_retry_on_empty_reply_then_error(bound):
    bound.llm.replies = ["", "No suggestions."]
    assert json.loads(advisor.handle_tool({"question": "q"}, session_id="s"))["advice"] == "No suggestions."
    bound.llm.replies = ["  ", "<think>only thinking</think>"]
    out = json.loads(advisor.handle_tool({"question": "q"}, session_id="s"))
    assert "no text, twice" in out["error"] and "own judgment" in out["error"]
    assert len(bound.llm.calls) == 4


def test_no_retry_on_timeout(bound):
    bound.llm.replies = [TimeoutError("read timed out"), "No suggestions."]
    out = json.loads(advisor.handle_tool({"question": "q"}, session_id="s"))
    assert "timed out" in out["error"] and len(bound.llm.calls) == 1
    assert advisor.STATS.failures == 1


def test_long_context_keeps_both_ends_with_a_marker(bound):
    draft = "OPENING " + "k" * 20000 + " CLOSING"
    advisor.handle_tool({"question": "check my draft", "context": draft}, session_id="s")
    content = bound.llm.calls[0]["messages"][1]["content"]
    assert "OPENING" in content and "CLOSING" in content and "chars omitted]" in content
    assert "k" * 7000 in content  # most of the 12,000-character allowance arrives
    assert "k" * 12001 not in content
    bound.llm.replies = ["No suggestions."]
    advisor.handle_tool({"question": "q", "context": "short draft"}, session_id="s")
    assert "short draft" in bound.llm.calls[1]["messages"][1]["content"]


def test_handler_never_raises(bound, monkeypatch):
    def broken():
        msg = "config exploded"
        raise RuntimeError(msg)

    monkeypatch.setattr(config, "load", broken)
    for args in (None, {}, {"question": 5, "stage": ["x"]}):
        assert "error" in json.loads(advisor.handle_tool(args, session_id=None))


def test_debug_dumps_only_under_data_dir(bound, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "load", lambda: dataclasses.replace(config.DEFAULTS, model="big-model", debug=True))
    monkeypatch.setattr(llm, "data_dir", lambda: tmp_path)
    bound.llm.replies = ["raw reply with sk-live-SECRET"]
    advisor.handle_tool({"question": "q"}, session_id="s")
    (dump,) = (tmp_path / "debug").iterdir()
    text = dump.read_text()
    assert "<brief>" in text and "raw reply" in text and "sk-live-SECRET" not in text
    monkeypatch.setattr(config, "load", lambda: dataclasses.replace(config.DEFAULTS, model="big-model"))
    advisor.handle_tool({"question": "q"}, session_id="s")
    assert len(list((tmp_path / "debug").iterdir())) == 1  # debug off: nothing written


class _Clock:
    """A fake time.monotonic that the fake LLM advances."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now


def test_deadline_bounds_the_retry(bound, monkeypatch):
    clock = _Clock()
    monkeypatch.setattr(advisor, "time", clock)

    def slow_empty(messages, **kwargs):
        clock.now += 15  # the first attempt takes 15 s and returns nothing
        return ""

    bound.llm.replies = [slow_empty, "No suggestions."]
    s = dataclasses.replace(config.DEFAULTS, model="big-model")
    with pytest.raises(llm.LlmError, match="ran out of time"):
        advisor.consult("s", "q", purpose="auto", s=s, deadline=clock.now + 17)
    assert len(bound.llm.calls) == 1 and bound.llm.calls[0]["timeout"] == 17
    # Without a deadline (tool, command), the retry still happens with the full timeout.
    bound.llm.replies = [slow_empty, "No suggestions."]
    assert advisor.consult("s", "q", purpose="tool", s=s)["advice"] == "No suggestions."
    assert [c["timeout"] for c in bound.llm.calls[1:]] == [180, 180]


def test_no_attempt_starts_too_close_to_the_deadline(bound):
    s = dataclasses.replace(config.DEFAULTS, model="big-model")
    with pytest.raises(llm.LlmError, match="ran out of time"):
        advisor.consult("s", "q", purpose="auto", s=s, deadline=time.monotonic() + 1)
    assert bound.llm.calls == []
