"""
tests/test_routing.py
----------------------
Unit tests for decide_next_node() – the conditional-edge router in
orchestrator.py.  This is the logic that prevents infinite retry loops, so
it is the single most important piece of control flow to lock down.

These tests are fully offline: decide_next_node is pure (it only reads the
state dict), so no LLM, network, or API key is required.
"""

from langgraph.graph import END

from orchestrator import MAX_RETRIES, decide_next_node


def test_end_decision_terminates():
    """next='end' should always route to END, regardless of retries."""
    assert decide_next_node({"next": "end", "retries": 0}) == END


def test_retry_under_cap_routes_to_fixer():
    """next='retry' with retries below the cap routes to the self-healing fixer."""
    assert decide_next_node({"next": "retry", "retries": 0}) == "fixer_agent"


def test_retry_at_cap_terminates():
    """Once retries reaches MAX_RETRIES, even 'retry' must terminate (no loop)."""
    assert decide_next_node({"next": "retry", "retries": MAX_RETRIES}) == END


def test_missing_next_defaults_to_end():
    """A missing 'next' key must not crash and must terminate safely."""
    assert decide_next_node({"retries": 0}) == END


def test_unknown_decision_terminates():
    """An unexpected routing value must terminate rather than loop."""
    assert decide_next_node({"next": "banana", "retries": 0}) == END
