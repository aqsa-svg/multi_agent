"""
agents/docker_agent.py
-----------------------
docker_agent – runs in parallel with github_agent after planner completes.

LOCAL-EXECUTION MODE (no Docker)
--------------------------------
Instead of spinning up a Docker container, this version runs the test suite
DIRECTLY on the host machine via the run_local_command subprocess tool.

The output contract is unchanged: state["docker_output"] is always
{stdout, stderr, exit_code}, so reviewer_agent and the conditional retry
edge behave exactly as before.

The command to run is configurable via the TEST_COMMAND env var
(default: "pytest -v").  We execute it directly (no extra LLM call) to keep
the run fast and avoid burning LLM tokens on something deterministic.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage

from state import AgentState
from tools.local_tools import run_local_command

load_dotenv()


def docker_agent(state: AgentState) -> dict:
    """
    LangGraph node function for the (local-execution) Docker agent.

    Graph position: planner_agent → docker_agent → reviewer_agent

    Runs TEST_COMMAND in the project directory via subprocess and stores the
    real stdout/stderr/exit_code in state["docker_output"].
    """
    print(">>> docker_agent: running local test command …", flush=True)
    task_plan = state.get("task_plan", [])

    # The command to run the test suite. Override in .env if needed, e.g.:
    #   TEST_COMMAND=python -m pytest tests/ -v
    test_command = os.getenv("TEST_COMMAND", "pytest -v")

    # Directory to run the tests in (defaults to the current project dir).
    test_cwd = os.getenv("TEST_CWD", ".")

    # ------------------------------------------------------------------ #
    # Execute the command locally via the run_local_command tool.        #
    # .invoke({...}) is how you call a LangChain @tool programmatically.  #
    # The returned dict already has the {stdout, stderr, exit_code} shape.#
    # ------------------------------------------------------------------ #
    docker_output = run_local_command.invoke(
        {"command": test_command, "cwd": test_cwd, "timeout_seconds": 30}
    )

    # Guarantee all three keys always exist so reviewer never KeyErrors.
    docker_output.setdefault("stdout", "")
    docker_output.setdefault("stderr", "")
    docker_output.setdefault("exit_code", -1)

    exit_code = docker_output["exit_code"]
    status = "PASS" if exit_code == 0 else "FAIL"

    # Build a short human-readable summary for the message log.
    output_preview = (docker_output["stdout"] or docker_output["stderr"])[:400]
    summary_message = AIMessage(
        content=(
            f"[docker_agent] Ran '{test_command}' locally – "
            f"exit_code={exit_code} [{status}]\n{output_preview}"
        )
    )

    return {
        "messages": [summary_message],
        "docker_output": docker_output,
    }
