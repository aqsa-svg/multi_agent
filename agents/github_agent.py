"""
agents/github_agent.py
-----------------------
github_agent – runs in parallel with docker_agent after planner completes.

DETERMINISTIC MODE (no LLM loop)
--------------------------------
The earlier version used an LLM-driven ReAct loop (create_react_agent), which
could loop or stall on Groq rate-limit back-off and hang the whole graph.

This version talks to the GitHub REST API DIRECTLY via PyGithub – no LLM
call – so it is fast, predictable, and never blocks the parallel join.

It gathers repository context (name, default branch, open-issue count) and
stores it in state["github_context"] for the reviewer to inspect.

Optional: set GITHUB_OPEN_ISSUE=true in .env to have this agent open a
"pipeline run" issue every execution (off by default to avoid issue spam).
"""

from __future__ import annotations

import os

from dotenv import load_dotenv
from github import Github, GithubException
from langchain_core.messages import AIMessage

from state import AgentState

load_dotenv()


def github_agent(state: AgentState) -> dict:
    """
    LangGraph node function for the GitHub agent.

    Graph position: planner_agent → github_agent → reviewer_agent

    Connects to GITHUB_REPO, reads basic repo context, and (optionally) opens
    an issue.  Returns a partial state update with github_context + a message.
    """
    print(">>> github_agent: connecting to GitHub …", flush=True)
    repo_name = os.getenv("GITHUB_REPO", "owner/repo")
    token = os.getenv("GITHUB_TOKEN")

    github_context: dict = {"repo": repo_name}

    try:
        # timeout=15 → never block forever on a slow/unreachable network.
        g = Github(token, timeout=15)
        repo = g.get_repo(repo_name)

        # Read only cheap, single-request attributes (avoid pagination calls).
        github_context.update(
            {
                "repo_full_name": repo.full_name,
                "default_branch": repo.default_branch,
                "private": repo.private,
                "connected": True,
            }
        )

        # ------------------------------------------------------------------ #
        # Optional issue creation, gated behind an env flag so we don't       #
        # create a new issue on every single run by default.                  #
        # NOTE: github_agent runs in PARALLEL with docker_agent, so it cannot #
        # yet know the test result here – the reviewer is the node that sees  #
        # both outputs and makes the pass/fail decision.                      #
        # ------------------------------------------------------------------ #
        # Only open an issue on the FIRST pass (retries == 0).  On self-healing
        # retry loops we skip issue creation so we don't spam a new issue every
        # time the fixer triggers another attempt.
        open_issue = os.getenv("GITHUB_OPEN_ISSUE", "false").lower() in ("true", "1", "yes")
        if open_issue and state.get("retries", 0) == 0:
            task_plan = state.get("task_plan", [])
            body = "Automated pipeline run.\n\nPlanned steps:\n" + "\n".join(
                f"- {s}" for s in task_plan
            )
            issue = repo.create_issue(
                title="[multi-agent] Automated pipeline run", body=body
            )
            github_context["issue_url"] = issue.html_url
            github_context["issue_number"] = issue.number

    except GithubException as exc:
        github_context.update({"connected": False, "error": f"{exc.status}: {exc.data}"})
    except Exception as exc:
        github_context.update({"connected": False, "error": str(exc)})

    # Build a short human-readable summary line.
    if github_context.get("connected"):
        summary = (
            f"connected to {github_context.get('repo_full_name')} "
            f"(branch={github_context.get('default_branch')})"
        )
        if "issue_url" in github_context:
            summary += f", opened issue {github_context['issue_url']}"
    else:
        summary = f"FAILED to connect: {github_context.get('error')}"

    summary_message = AIMessage(content=f"[github_agent] {summary}")

    return {
        "messages": [summary_message],
        "github_context": github_context,
    }
