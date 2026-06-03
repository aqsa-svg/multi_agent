"""
sample_app.py
--------------
A tiny demo module that the test suite exercises.  It exists so the
self-healing loop has something real to repair:

  1. Introduce a bug here (e.g. make `add` return `a - b`).
  2. Run `python main.py` – the tests fail, the reviewer routes to retry,
     and fixer_agent (with FIX_TARGET=sample_app.py) patches this file.
  3. The pipeline re-runs and the tests pass.

In normal use these functions are correct, so the suite is green.
"""

from __future__ import annotations


def add(a: int, b: int) -> int:
    """Return the sum of two numbers."""
    return a + b


def multiply(a: int, b: int) -> int:
    """Return the product of two numbers."""
    return a * b
