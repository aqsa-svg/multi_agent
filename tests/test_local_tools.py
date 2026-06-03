"""
tests/test_local_tools.py
--------------------------
Tests the run_local_command tool's output contract – the {stdout, stderr,
exit_code} shape that the entire graph depends on.  Uses the local Python
interpreter so the tests are cross-platform (Windows / Linux / macOS).
"""

import sys

from tools.local_tools import run_local_command


def _run(command: str, timeout: int = 30) -> dict:
    """Helper: invoke the @tool the same way the agents do."""
    return run_local_command.invoke(
        {"command": command, "cwd": ".", "timeout_seconds": timeout}
    )


def test_successful_command_exit_zero():
    result = _run(f'{sys.executable} -c "print(\'hello\')"')
    assert result["exit_code"] == 0
    assert "hello" in result["stdout"]


def test_failing_command_nonzero_exit():
    result = _run(f'{sys.executable} -c "import sys; sys.exit(3)"')
    assert result["exit_code"] == 3


def test_output_always_has_contract_keys():
    """Every result must have all three keys so reviewer never KeyErrors."""
    result = _run(f'{sys.executable} --version')
    for key in ("stdout", "stderr", "exit_code"):
        assert key in result


def test_timeout_returns_minus_one():
    """A command exceeding the timeout returns exit_code -1, not a crash."""
    result = _run(f'{sys.executable} -c "import time; time.sleep(5)"', timeout=1)
    assert result["exit_code"] == -1
