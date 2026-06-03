"""
agents/planner_agent.py
------------------------
planner_agent – the first node in the LangGraph pipeline.

Responsibility:
  Read the last HumanMessage from state["messages"], send it to the Groq LLM,
  and ask it to decompose the request into an ordered list of atomic steps.

State mutations (partial dict returned):
  messages   – append the LLM's planning response as an AIMessage
  task_plan  – list[str] of step strings parsed from the LLM reply

The planner does NOT call any external services; it is a pure reasoning step.
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from state import AgentState

# Load .env so GOOGLE_API_KEY is available when this module is imported.
load_dotenv()


def _build_llm() -> ChatGroq:
    """Instantiate the Groq LLM used by the planner."""
    return ChatGroq(
        model="llama-3.1-8b-instant",
        groq_api_key=os.getenv("GROQ_API_KEY"),
        temperature=0.2,  # low temperature → deterministic, structured output
        timeout=30,        # fail after 30s instead of hanging forever
        max_retries=2,     # short TPM waits (~50ms) resolve on retry
    )


# System prompt that instructs Gemini to produce a numbered plan.
_SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a senior DevOps engineer acting as a task planner. "
        "When given a task description, decompose it into a numbered list of "
        "concrete, atomic steps.  Each step must be one short sentence. "
        "Output ONLY the numbered list – no preamble, no explanation. "
        "Example format:\n"
        "1. Clone the repository to a temp directory.\n"
        "2. Build a Docker image from the Dockerfile.\n"
        "3. Run pytest inside the container.\n"
        "4. Open a GitHub issue if any tests fail.\n"
    )
)


def parse_plan(plan_text: str) -> list[str]:
    """
    Parse a numbered-list plan from raw LLM text into a clean list of steps.

    Pure function (no I/O) so it can be unit-tested without calling the LLM.
    Accepts lines like "1. ...", "1) ...", "1 ...".  If no numbered lines are
    found, falls back to treating every non-empty line as a step.
    """
    task_plan: list[str] = []
    for line in plan_text.strip().splitlines():
        stripped = line.strip()
        if stripped and stripped[0].isdigit():
            # Remove the leading "N. " prefix to store clean step text.
            parts = stripped.split(maxsplit=1)
            step_text = parts[1].lstrip(". )") if len(parts) > 1 else stripped
            task_plan.append(step_text)

    if not task_plan:
        task_plan = [line.strip() for line in plan_text.splitlines() if line.strip()]

    return task_plan


def planner_agent(state: AgentState) -> dict:
    """
    LangGraph node function for the planner agent.

    Receives the full AgentState, returns a *partial* state dict with only
    the keys it wants to update.  LangGraph merges this into the shared state.

    Graph position: entry point → [github_agent, docker_agent] (parallel)
    """
    print(">>> planner_agent: calling Groq …", flush=True)

    # ------------------------------------------------------------------ #
    # Extract the task description from the last HumanMessage.            #
    # We fall back to a default task if messages is empty so the graph    #
    # can be tested without an explicit user message.                     #
    # ------------------------------------------------------------------ #
    human_messages = [m for m in state.get("messages", []) if isinstance(m, HumanMessage)]
    if human_messages:
        task_description = human_messages[-1].content
    else:
        task_description = "No task provided – please add a HumanMessage to state."

    # ------------------------------------------------------------------ #
    # Call the LLM with the system prompt + user task.                    #
    # Wrapped in try/except so an LLM/network failure degrades gracefully #
    # (single-step fallback plan) instead of crashing the whole graph.    #
    # ------------------------------------------------------------------ #
    try:
        llm = _build_llm()
        response = llm.invoke([_SYSTEM_PROMPT, HumanMessage(content=task_description)])
        plan_text = response.content
        task_plan = parse_plan(plan_text)
    except Exception as exc:
        print(f">>> planner_agent: LLM call failed ({exc}); using fallback plan.", flush=True)
        plan_text = f"(LLM unavailable: {exc})"
        task_plan = [task_description]

    # Append the planner's response to the shared message history.
    planner_message = AIMessage(
        content=f"[planner_agent] Task plan created with {len(task_plan)} steps:\n{plan_text}"
    )

    # Return ONLY the keys this agent mutates.
    # LangGraph merges these into the canonical AgentState.
    return {
        "messages": [planner_message],   # reducer appends (Annotated[list, add])
        "task_plan": task_plan,           # overwrites previous plan (last-write-wins)
    }
