"""
main.py
--------
Entry point for the Multi-Agent Orchestration System.

Compiles the LangGraph pipeline and invokes it with the sample task:

    "Clone the repo, run the test suite in a Docker container, and open a
     GitHub issue if any tests fail."

Run with:
    python main.py

The script also exposes a minimal FastAPI app (imported by uvicorn in
api_server.py / run with `uvicorn main:app`) for HTTP-based invocation.
"""

from __future__ import annotations

import json
import sys

# Ensure UTF-8 console output on Windows so the pipeline never crashes on the
# default cp1252 codec when printing box-drawing chars / ellipses, e.g. when
# stdout is piped or redirected (`python main.py | tail`).
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except (AttributeError, ValueError):  # non-reconfigurable stream
    pass

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

# Load environment variables from .env before importing any agent modules
# (agents import the LLM client at function call time, but load_dotenv here
#  ensures the keys are ready in case anything reads them at import).
load_dotenv()

from orchestrator import graph  # noqa: E402  (after load_dotenv)

# --------------------------------------------------------------------------- #
# Sample task                                                                  #
# --------------------------------------------------------------------------- #

SAMPLE_TASK = (
    "Clone the repo, run the test suite in a Docker container, "
    "and open a GitHub issue if any tests fail."
)


def run_pipeline(task: str = SAMPLE_TASK) -> dict:
    """
    Invoke the compiled LangGraph graph with the given task string.

    The initial state contains a single HumanMessage.  Every node then
    appends to state["messages"] so the full conversation history is
    preserved in the final state.

    Returns the complete final AgentState dict.
    """
    # ------------------------------------------------------------------ #
    # Initial state                                                        #
    # Only "messages" is populated at the start.  All other fields are    #
    # intentionally absent – each agent writes its own field when it runs.#
    # ------------------------------------------------------------------ #
    initial_state = {
        "messages": [HumanMessage(content=task)],
        "task_plan": [],
        "github_context": {},
        "docker_output": {"stdout": "", "stderr": "", "exit_code": -1},
        "review_result": "",
        "next": "",
    }

    print("=" * 60)
    print("Multi-Agent Orchestration System")
    print("=" * 60)
    print(f"\nTask: {task}\n")
    print("Starting graph execution …\n")

    # graph.invoke() runs the pipeline synchronously and returns the final
    # merged AgentState after all nodes (including any retries) complete.
    final_state = graph.invoke(initial_state)

    # ------------------------------------------------------------------ #
    # Print results                                                        #
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)

    print("\n── Task Plan ──")
    for i, step in enumerate(final_state.get("task_plan", []), 1):
        print(f"  {i}. {step}")

    print("\n── Docker Output ──")
    docker = final_state.get("docker_output", {})
    print(f"  Exit code : {docker.get('exit_code', 'N/A')}")
    print(f"  Stdout    : {docker.get('stdout', '')[:300]}")
    print(f"  Stderr    : {docker.get('stderr', '')[:300]}")

    print("\n── GitHub Context ──")
    gh = final_state.get("github_context", {})
    # Pretty-print the GitHub context (excluding verbose tool_calls list).
    gh_summary = {k: v for k, v in gh.items() if k != "tool_calls"}
    print(json.dumps(gh_summary, indent=2, default=str)[:800])

    print("\n── Review Result ──")
    print(final_state.get("review_result", "No review generated."))

    print("\n── Message History ──")
    for msg in final_state.get("messages", []):
        role = type(msg).__name__.replace("Message", "")
        content_preview = str(msg.content)[:120].replace("\n", " ")
        print(f"  [{role}] {content_preview}")

    print("\n" + "=" * 60)
    return final_state


# --------------------------------------------------------------------------- #
# FastAPI app (optional HTTP interface)                                        #
# --------------------------------------------------------------------------- #

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(
    title="Multi-Agent Orchestration API",
    description="HTTP interface for the LangGraph multi-agent pipeline.",
    version="1.0.0",
)


class TaskRequest(BaseModel):
    task: str = SAMPLE_TASK


class PipelineResponse(BaseModel):
    task_plan: list[str]
    docker_exit_code: int
    review_result: str
    next: str


@app.post("/run", response_model=PipelineResponse)
def run_task(request: TaskRequest) -> PipelineResponse:
    """
    POST /run – invoke the multi-agent pipeline with a custom task.

    Example curl:
        curl -X POST http://localhost:8000/run \\
             -H "Content-Type: application/json" \\
             -d '{"task": "Run tests and open a GitHub issue on failure."}'
    """
    final_state = run_pipeline(request.task)
    return PipelineResponse(
        task_plan=final_state.get("task_plan", []),
        docker_exit_code=final_state.get("docker_output", {}).get("exit_code", -1),
        review_result=final_state.get("review_result", ""),
        next=final_state.get("next", "end"),
    )


@app.get("/health")
def health_check() -> dict:
    """GET /health – liveness probe."""
    return {"status": "ok"}


# --------------------------------------------------------------------------- #
# CLI entry point                                                              #
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    # Support an optional task argument: python main.py "custom task here"
    task = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else SAMPLE_TASK
    run_pipeline(task)
