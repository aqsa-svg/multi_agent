"""
tests/test_app.py
------------------
Tests for sample_app – the module the self-healing fixer_agent repairs.

If you break sample_app.py (e.g. change `add` to subtract), these tests fail,
which triggers the fixer → retry → re-test self-healing loop.
"""

from sample_app import add, multiply


def test_add():
    assert add(2, 3) == 5
    assert add(-1, 1) == 0


def test_multiply():
    assert multiply(4, 5) == 20
    assert multiply(0, 99) == 0
