"""
tests/test_fixer.py
--------------------
Unit tests for fixer_agent.extract_code – the pure helper that strips
markdown code fences from an LLM reply so we write clean source to disk.
Fully offline (no LLM call).
"""

from agents.fixer_agent import extract_code


def test_extract_plain_code():
    code = "def add(a, b):\n    return a + b"
    assert extract_code(code) == code


def test_extract_python_fenced():
    raw = "```python\ndef add(a, b):\n    return a + b\n```"
    assert extract_code(raw) == "def add(a, b):\n    return a + b"


def test_extract_bare_fenced():
    raw = "```\nx = 1\n```"
    assert extract_code(raw) == "x = 1"


def test_extract_strips_surrounding_prose_block():
    raw = "Here is the fix:\n```python\nvalue = 42\n```\nHope that helps!"
    assert extract_code(raw) == "value = 42"
