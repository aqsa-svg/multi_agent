"""
agents/fixer_agent.py
----------------------
fixer_agent – the "self-healing" node that makes RETRY meaningful.

Without this node, a retry just re-runs the same failing tests and fails
again.  The fixer reads the failing test output, looks at the offending
source file, asks the LLM for a corrected version, and writes it back to
disk.  The subsequent retry then re-runs the tests against the patched code.

Graph position (retry path):
    reviewer_agent --(next='retry')--> fixer_agent --> planner_agent --> ...

Safety:
  - The fixer may ONLY edit the single file named in the FIX_TARGET env var
    (an allowlist).  It will never touch the test files, so it can't "cheat"
    by weakening the tests, and can't modify arbitrary files.
  - If tests already passed, FIX_TARGET is unset/missing, or the LLM call
    fails, the fixer no-ops gracefully and the pipeline continues unchanged.

Enable by setting FIX_TARGET in .env, e.g.  FIX_TARGET=sample_app.py
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from state import AgentState

load_dotenv()


_SYSTEM_PROMPT = SystemMessage(
    content=(
        "You are a senior Python engineer fixing a bug. You will receive the "
        "full current contents of ONE source file and the failing test output. "
        "Return the COMPLETE corrected contents of that file and nothing else. "
        "Do not add explanations, markdown fences, or commentary — output only "
        "valid Python source for the whole file."
    )
)


def extract_code(llm_output: str) -> str:
    """
    Strip optional markdown code fences from an LLM reply, returning raw code.

    Pure function (no I/O) so it can be unit-tested.  Handles ```python … ```
    and ``` … ``` fences as well as bare code with no fences.
    """
    text = llm_output.strip()
    if "```" not in text:
        return text

    # Take the content of the first fenced block.
    after_open = text.split("```", 1)[1]
    # Drop an optional language tag on the opening fence line (e.g. "python").
    if "\n" in after_open:
        first_line, rest = after_open.split("\n", 1)
        if first_line.strip().isalpha():
            after_open = rest
    # Cut off at the closing fence, if present.
    code = after_open.split("```", 1)[0]
    return code.strip()


def fixer_agent(state: AgentState) -> dict:
    """
    LangGraph node: attempt to patch FIX_TARGET based on the test failure.

    Returns a partial state update containing only a status message.  The real
    side effect is rewriting the FIX_TARGET file on disk so the next test run
    sees the corrected code.
    """
    print(">>> fixer_agent: attempting to repair failing code …", flush=True)

    docker_output = state.get("docker_output", {})
    exit_code = docker_output.get("exit_code", -1)
    target = os.getenv("FIX_TARGET", "").strip()

    # --- Guard conditions: no-op gracefully ----------------------------- #
    if exit_code == 0:
        msg = "[fixer_agent] Tests already passed – nothing to fix."
        print(">>> fixer_agent: tests passed, skipping.", flush=True)
        return {"messages": [AIMessage(content=msg)]}

    if not target or not os.path.isfile(target):
        msg = (
            "[fixer_agent] No fixable target (set FIX_TARGET to an existing "
            f"source file). FIX_TARGET={target!r}. Skipping repair."
        )
        print(">>> fixer_agent: no valid FIX_TARGET, skipping.", flush=True)
        return {"messages": [AIMessage(content=msg)]}

    # --- Read the failing source + test output -------------------------- #
    with open(target, "r", encoding="utf-8") as fh:
        original_code = fh.read()

    failure_output = (docker_output.get("stdout", "") + "\n" + docker_output.get("stderr", ""))[:2000]

    user_message = HumanMessage(
        content=(
            f"File `{target}` is failing its tests.\n\n"
            f"--- Failing test output ---\n{failure_output}\n\n"
            f"--- Current contents of {target} ---\n{original_code}\n\n"
            "Return the complete corrected file contents."
        )
    )

    # --- Ask the LLM for a fix, write it back --------------------------- #
    try:
        llm = ChatGroq(
            model="llama-3.1-8b-instant",
            groq_api_key=os.getenv("GROQ_API_KEY"),
            temperature=0,
            timeout=30,
            max_retries=2,
        )
        response = llm.invoke([_SYSTEM_PROMPT, user_message])
        fixed_code = extract_code(response.content)

        if not fixed_code or fixed_code == original_code:
            msg = f"[fixer_agent] LLM produced no usable change for {target}."
            return {"messages": [AIMessage(content=msg)]}

        with open(target, "w", encoding="utf-8") as fh:
            fh.write(fixed_code + ("\n" if not fixed_code.endswith("\n") else ""))

        msg = f"[fixer_agent] Patched {target} ({len(fixed_code)} chars). Retrying tests."
        print(f">>> fixer_agent: wrote fix to {target}.", flush=True)
        return {"messages": [AIMessage(content=msg)]}

    except Exception as exc:
        msg = f"[fixer_agent] Repair attempt failed ({exc}); retrying unchanged."
        print(f">>> fixer_agent: error during repair ({exc}).", flush=True)
        return {"messages": [AIMessage(content=msg)]}
