"""
agents/reviewer_agent.py
-------------------------
reviewer_agent – the final convergence node.

Responsibility:
  Receive the merged state (which now contains both github_context from
  github_agent AND docker_output from docker_agent), send everything to
  Gemini for a plain-English review, and set state["next"] to either
  "end" or "retry".

  "retry" → the conditional edge in orchestrator.py loops the pipeline
            back to planner_agent for another attempt.
  "end"   → the graph terminates (routes to the END sentinel).

State mutations (partial dict returned):
  messages       – append the review AIMessage
  review_result  – human-readable summary string
  next           – routing key consumed by decide_next_node()
"""

from __future__ import annotations

import json
import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from state import AgentState

load_dotenv()

_SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a senior QA engineer reviewing an automated pipeline run. "
        "You will receive:\n"
        "  1. The task plan that was executed.\n"
        "  2. The Docker container output (stdout, stderr, exit code).\n"
        "  3. The GitHub operations that were performed.\n\n"
        "Respond with a JSON object with exactly these keys:\n"
        "  decision   : 'end' if everything succeeded, 'retry' if there were failures\n"
        "  summary    : 2-4 sentence human-readable review\n"
        "  issues     : list of strings describing problems found (empty list if none)\n\n"
        "Base the decision on the container exit_code: 0 → 'end', non-zero → 'retry'. "
        "Also set 'retry' if GitHub operations reported errors."
    )
)


def parse_review_decision(raw_response: str) -> tuple[str, str, list[str]]:
    """
    Parse the reviewer LLM's reply into (decision, summary, issues).

    Pure function (no I/O) so it can be unit-tested without calling the LLM.
    The LLM is asked for a JSON object {decision, summary, issues}; this
    extracts it robustly and guards the routing value:

      - decision is forced to one of {"end", "retry"} (defaults to "end" so a
        parse failure can never cause an infinite retry loop)
      - if no valid JSON is found, falls back to keyword detection
    """
    decision = "end"   # safe default: don't loop forever on parse failure
    summary = raw_response
    issues: list[str] = []

    try:
        json_start = raw_response.index("{")
        parsed = json.loads(raw_response[json_start:])
        decision = parsed.get("decision", "end").lower().strip()
        summary = parsed.get("summary", raw_response)
        issues = parsed.get("issues", [])
        if decision not in ("end", "retry"):
            decision = "end"
    except (ValueError, json.JSONDecodeError):
        if "retry" in raw_response.lower():
            decision = "retry"

    return decision, summary, issues


def reviewer_agent(state: AgentState) -> dict:
    """
    LangGraph node function for the reviewer agent.

    This node is the JOIN point for the two parallel branches.  LangGraph
    guarantees it only runs after BOTH github_agent AND docker_agent have
    written their outputs to the shared state.

    Graph position: [github_agent, docker_agent] → reviewer → END / planner
    """
    print(">>> reviewer_agent: calling Groq …", flush=True)

    # Pull the relevant pieces from the now-merged state.
    task_plan = state.get("task_plan", [])
    docker_output = state.get("docker_output", {})
    github_context = state.get("github_context", {})

    # ------------------------------------------------------------------ #
    # Build the review prompt by serialising state sections as JSON.      #
    # This gives the LLM a structured, unambiguous view of what happened. #
    # ------------------------------------------------------------------ #
    review_payload = {
        "task_plan": task_plan,
        "docker_output": {
            "stdout": docker_output.get("stdout", "")[:400],   # small cap → fewer tokens
            "stderr": docker_output.get("stderr", "")[:400],
            "exit_code": docker_output.get("exit_code", -1),
        },
        "github_context": {
            k: (str(v)[:500] if isinstance(v, str) else v)
            for k, v in github_context.items()
            if k != "tool_calls"  # omit verbose low-level call log
        },
    }

    user_message = HumanMessage(
        content=f"Review the following pipeline run:\n\n```json\n{json.dumps(review_payload, indent=2)}\n```"
    )

    # ------------------------------------------------------------------ #
    # Call the LLM, then parse its JSON decision.  If the LLM call fails  #
    # we fall back to a deterministic decision based on the test exit     #
    # code, so the reviewer is robust even when the model is unavailable. #
    # ------------------------------------------------------------------ #
    try:
        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=os.getenv("GROQ_API_KEY"),
            temperature=0,
            timeout=30,        # fail after 30s instead of hanging forever
            max_retries=2,     # short TPM waits (~50ms) resolve on retry
        )
        response = llm.invoke([_SYSTEM_PROMPT, user_message])
        raw_response = response.content
        decision, summary, issues = parse_review_decision(raw_response)
    except Exception as exc:
        # Deterministic fallback: tests passed (exit 0) → end, else retry.
        exit_code = docker_output.get("exit_code", -1)
        decision = "end" if exit_code == 0 else "retry"
        summary = f"LLM review unavailable ({exc}); decided from exit_code={exit_code}."
        issues = [] if exit_code == 0 else [f"Tests failed with exit_code={exit_code}"]
        print(f">>> reviewer_agent: LLM call failed ({exc}); using exit-code fallback.", flush=True)

    # Build a nicely formatted review_result for human consumption.
    issues_text = "\n".join(f"  - {issue}" for issue in issues) if issues else "  None"
    review_result = (
        f"Decision: {decision.upper()}\n\n"
        f"Summary:\n{summary}\n\n"
        f"Issues found:\n{issues_text}"
    )

    review_message = AIMessage(
        content=f"[reviewer_agent] {review_result}"
    )

    # `next` is the routing key read by decide_next_node() in orchestrator.py.
    # "retries": 1 is ADDED to the running total (Annotated[int, add] reducer)
    # so decide_next_node can cap how many times we loop back to the planner.
    return {
        "messages": [review_message],
        "review_result": review_result,
        "next": decision,          # "end" → terminate, "retry" → back to planner
        "retries": 1,              # increments the global retry counter
    }
