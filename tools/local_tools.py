"""
tools/local_tools.py
---------------------
LangChain @tool wrapper that runs a shell command directly on the host
machine via Python's subprocess module (NO Docker).

This is the Docker-free alternative used by docker_agent: it executes the
command in a subprocess, captures stdout / stderr, and returns the exit
code in the same {stdout, stderr, exit_code} shape the rest of the graph
expects.

WARNING: this runs commands on your real machine with your permissions.
Only use it for trusted commands (e.g. your own test suite).
"""

from __future__ import annotations

import subprocess

from langchain_core.tools import tool


@tool
def run_local_command(command: str, cwd: str = ".", timeout_seconds: int = 120) -> dict:
    """
    Run a shell command locally and capture its output.

    Use this to run a test suite or build step on the host machine without
    Docker, e.g. 'pytest tests/ -v' or 'python -m pytest'.

    Args:
        command:         The shell command to execute.
        cwd:             Working directory to run the command in (default: '.').
        timeout_seconds: Max seconds to wait before killing the process.

    Returns:
        dict with keys:
          stdout    (str) – captured standard output
          stderr    (str) – captured standard error
          exit_code (int) – process return code (0 = success)
    """
    try:
        # shell=True lets us pass a full command string with args/pipes.
        completed = subprocess.run(
            command,
            shell=True,
            cwd=cwd,
            capture_output=True,
            text=True,                 # decode bytes → str automatically
            timeout=timeout_seconds,
        )
        return {
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "exit_code": completed.returncode,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "stdout": exc.stdout or "",
            "stderr": f"Command timed out after {timeout_seconds}s.",
            "exit_code": -1,
        }
    except Exception as exc:  # command not found, permission error, etc.
        return {
            "stdout": "",
            "stderr": f"Local execution error: {exc}",
            "exit_code": -1,
        }
