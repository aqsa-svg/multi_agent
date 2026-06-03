"""
tests/test_parsing.py
----------------------
Unit tests for the pure parsing helpers extracted from the LLM agents:

  - planner_agent.parse_plan          – numbered-list → list[str]
  - reviewer_agent.parse_review_decision – LLM JSON reply → (decision, …)

Both are pure functions, so we can verify the project's "understanding" of
LLM output without ever calling an LLM.
"""

from agents.planner_agent import parse_plan
from agents.reviewer_agent import parse_review_decision


# --------------------------------------------------------------------------- #
# parse_plan                                                                   #
# --------------------------------------------------------------------------- #

def test_parse_plan_numbered_list():
    text = "1. Clone the repo.\n2. Run pytest.\n3. Open an issue."
    assert parse_plan(text) == ["Clone the repo.", "Run pytest.", "Open an issue."]


def test_parse_plan_paren_style():
    text = "1) First step\n2) Second step"
    assert parse_plan(text) == ["First step", "Second step"]


def test_parse_plan_falls_back_to_nonempty_lines():
    """If the LLM ignores the numbered format, every non-empty line is a step."""
    text = "do this\ndo that"
    assert parse_plan(text) == ["do this", "do that"]


def test_parse_plan_ignores_blank_lines():
    text = "1. step one\n\n\n2. step two\n"
    assert parse_plan(text) == ["step one", "step two"]


# --------------------------------------------------------------------------- #
# parse_review_decision                                                        #
# --------------------------------------------------------------------------- #

def test_parse_review_clean_json():
    raw = '{"decision": "end", "summary": "All good", "issues": []}'
    decision, summary, issues = parse_review_decision(raw)
    assert decision == "end"
    assert summary == "All good"
    assert issues == []


def test_parse_review_retry_with_issues():
    raw = '{"decision": "retry", "summary": "Tests failed", "issues": ["x failed"]}'
    decision, _, issues = parse_review_decision(raw)
    assert decision == "retry"
    assert issues == ["x failed"]


def test_parse_review_json_with_preamble():
    """LLMs often prefix prose before the JSON – we should still find it."""
    raw = 'Here is my review:\n```json\n{"decision": "end", "summary": "ok", "issues": []}\n```'
    decision, _, _ = parse_review_decision(raw)
    assert decision == "end"


def test_parse_review_invalid_value_defaults_to_end():
    """An out-of-range decision must default to 'end' (never loop forever)."""
    raw = '{"decision": "explode", "summary": "?", "issues": []}'
    decision, _, _ = parse_review_decision(raw)
    assert decision == "end"


def test_parse_review_garbage_defaults_to_end():
    """Non-JSON with no 'retry' keyword falls back to the safe 'end' default."""
    decision, _, _ = parse_review_decision("the model said nothing useful")
    assert decision == "end"


def test_parse_review_garbage_with_retry_keyword():
    """Non-JSON text mentioning 'retry' is detected by the keyword fallback."""
    decision, _, _ = parse_review_decision("I think we should retry this run")
    assert decision == "retry"
