"""
agents/docker_agent.py
-----------------------
docker_agent – runs in parallel with github_agent after planner completes.

Executes the project's test suite and writes the result to
state["docker_output"].  It supports TWO execution backends and is fully
transparent about which one ran (see the "execution_mode" key it adds):

  1. DOCKER MODE  (USE_DOCKER=true)
     Spins up a fresh, isolated `python:3.12-slim` container, bind-mounts the
     project into it, installs dependencies, and runs the test command inside
     the container via tools.docker_tools.run_docker_container.  This is real
     container-based isolation.

  2. LOCAL MODE   (USE_DOCKER=false – the default)
     Runs the test command directly on the host via subprocess.  Faster and
     dependency-free, ideal for quick iteration and CI without a daemon.

If Docker is requested but the daemon is unreachable, the agent AUTOMATICALLY
falls back to local execution and says so – it never crashes the pipeline.

The output contract is unchanged: state["docker_output"] always contains
{stdout, stderr, exit_code} (plus the informational "execution_mode"), so
reviewer_agent and the conditional retry edge behave exactly as before.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage

from state import AgentState
from tools.local_tools import run_local_command

load_dotenv()


def _truthy(value: str | None) -> bool:
    """Interpret common 'true'-ish env var spellings as a boolean."""
    return (value or "").strip().lower() in ("1", "true", "yes", "on")


def _run_in_docker(test_command: str, timeout_seconds: int) -> dict:
    """
    Run the test command inside a Docker container with the project mounted.

    Imports docker_tools lazily so the project still works (in local mode)
    on machines that don't have the `docker` package or daemon installed.
    Raises on any Docker problem so the caller can fall back to local mode.
    """
    from tools.docker_tools import run_docker_container

    project_dir = os.path.abspath(os.getenv("TEST_CWD", "."))

    # Inside the container we install the project's requirements (so imports
    # like langgraph resolve) and then run the test command.  `-q` keeps pip
    # output short; the install is cached by Docker's layer/image cache on
    # subsequent runs of the same image.
    container_command = (
        "pip install -q -r requirements.txt 2>/dev/null; "
        f"{test_command}"
    )

    return run_docker_container.invoke(
        {
            "command": container_command,
            "working_dir": "/workspace",
            "mount_dir": project_dir,
            "timeout_seconds": timeout_seconds,
        }
    )


def docker_agent(state: AgentState) -> dict:
    """
    LangGraph node function for the Docker agent.

    Graph position: planner_agent → docker_agent → reviewer_agent

    Runs TEST_COMMAND either inside a Docker container (USE_DOCKER=true) or
    locally (default), and stores the real stdout/stderr/exit_code in
    state["docker_output"].
    """
    # The command to run the test suite. Override in .env if needed, e.g.:
    #   TEST_COMMAND=python -m pytest tests/ -v
    test_command = os.getenv("TEST_COMMAND", "python -m pytest tests/ -v")
    test_cwd = os.getenv("TEST_CWD", ".")
    use_docker = _truthy(os.getenv("USE_DOCKER"))

    execution_mode = "local"
    docker_output: dict = {}

    if use_docker:
        # Docker takes longer (image start + pip install), so allow more time.
        docker_timeout = int(os.getenv("DOCKER_TIMEOUT", "300"))
        print(">>> docker_agent: running tests in a Docker container …", flush=True)
        try:
            docker_output = _run_in_docker(test_command, docker_timeout)
            execution_mode = "docker"
        except Exception as exc:  # daemon down, docker pkg missing, etc.
            print(
                f">>> docker_agent: Docker unavailable ({exc}); "
                "falling back to LOCAL execution.",
                flush=True,
            )
            docker_output = {}  # fall through to local run below

    if execution_mode == "local":
        print(">>> docker_agent: running tests locally (subprocess) …", flush=True)
        docker_output = run_local_command.invoke(
            {"command": test_command, "cwd": test_cwd, "timeout_seconds": 60}
        )

    # Guarantee all three keys always exist so reviewer never KeyErrors.
    docker_output.setdefault("stdout", "")
    docker_output.setdefault("stderr", "")
    docker_output.setdefault("exit_code", -1)
    # Informational only – tells the reviewer / reader which backend ran.
    docker_output["execution_mode"] = execution_mode

    exit_code = docker_output["exit_code"]
    status = "PASS" if exit_code == 0 else "FAIL"

    # Build a short human-readable summary for the message log.
    output_preview = (docker_output["stdout"] or docker_output["stderr"])[:400]
    summary_message = AIMessage(
        content=(
            f"[docker_agent] Ran '{test_command}' via {execution_mode.upper()} – "
            f"exit_code={exit_code} [{status}]\n{output_preview}"
        )
    )

    return {
        "messages": [summary_message],
        "docker_output": docker_output,
    }
