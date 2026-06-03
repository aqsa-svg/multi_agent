"""
tests/test_docker_agent.py
---------------------------
Tests the docker_agent node in LOCAL mode (no Docker daemon required).

We override TEST_COMMAND with a trivial command via monkeypatch so the agent
does NOT recursively invoke the real pytest suite while pytest is running.
"""

import sys

from agents.docker_agent import _truthy, docker_agent


def test_truthy_accepts_common_spellings():
    assert _truthy("true")
    assert _truthy("1")
    assert _truthy("YES")
    assert _truthy("on")
    assert not _truthy("false")
    assert not _truthy("")
    assert not _truthy(None)


def test_docker_agent_local_mode_success(monkeypatch):
    monkeypatch.setenv("USE_DOCKER", "false")
    monkeypatch.setenv("TEST_COMMAND", f'{sys.executable} -c "print(\'ok\')"')
    monkeypatch.setenv("TEST_CWD", ".")

    result = docker_agent({})

    output = result["docker_output"]
    assert output["execution_mode"] == "local"
    assert output["exit_code"] == 0
    # Contract: all three keys present so reviewer never KeyErrors.
    for key in ("stdout", "stderr", "exit_code"):
        assert key in output
    # The node always appends exactly one summary message.
    assert len(result["messages"]) == 1


def test_docker_agent_reports_failure(monkeypatch):
    monkeypatch.setenv("USE_DOCKER", "false")
    monkeypatch.setenv("TEST_COMMAND", f'{sys.executable} -c "import sys; sys.exit(1)"')
    monkeypatch.setenv("TEST_CWD", ".")

    result = docker_agent({})

    assert result["docker_output"]["exit_code"] == 1
    assert result["docker_output"]["execution_mode"] == "local"
