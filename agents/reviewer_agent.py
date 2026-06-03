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


def reviewer_agent(state: AgentState) -> dict:
    """
    LangGraph node function for the reviewer agent.

    This node is the JOIN point for the two parallel branches.  LangGraph
    guarantees it only runs after BOTH github_agent AND docker_agent have
    written their outputs to the shared state.

    Graph position: [github_agent, docker_agent] → reviewer → END / planner
    """
    print(">>> reviewer_agent: calling Groq …", flush=True)
    llm = ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0,
        timeout=30,        # fail after 30s instead of hanging forever
        max_retries=2,     # short TPM waits (~50ms) resolve on retry
    )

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

    response = llm.invoke([_SYSTEM_PROMPT, user_message])
    raw_response: str = response.content

    # ------------------------------------------------------------------ #
    # Parse the JSON the LLM was instructed to produce.                   #
    # ------------------------------------------------------------------ #
    decision = "end"   # safe default: don't loop forever on parse failure
    summary = raw_response
    issues: list[str] = []

    try:
        json_start = raw_response.index("{")
        parsed = json.loads(raw_response[json_start:])
        decision = parsed.get("decision", "end").lower().strip()
        summary = parsed.get("summary", raw_response)
        issues = parsed.get("issues", [])
        # Guard: only accept known routing values.
        if decision not in ("end", "retry"):
            decision = "end"
    except (ValueError, json.JSONDecodeError):
        # If JSON parsing fails, fall back to keyword detection in raw text.
        if "retry" in raw_response.lower():
            decision = "retry"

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
