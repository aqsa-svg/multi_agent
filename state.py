"""
state.py
--------
Single source of truth for the shared graph state.

Every agent node receives the *full* AgentState and returns a *partial* dict
containing only the keys it wants to update.  LangGraph merges partial updates
into the canonical state before the next node runs.

The `Annotated[list, add]` on `messages` tells LangGraph to *append* new
messages rather than overwrite the whole list – this is the standard pattern
for conversation history in LangGraph / LangChain pipelines.
"""

from __future__ import annotations

from operator import add
from typing import Annotated, TypedDict

from langchain_core.messages import BaseMessage


class AgentState(TypedDict):
    # ------------------------------------------------------------------ #
    # messages                                                             #
    # `Annotated[…, add]` is the LangGraph reducer annotation.            #
    # When two parallel branches both append to messages, LangGraph        #
    # concatenates the two lists instead of letting one overwrite the      #
    # other.  Every node should append an AIMessage / HumanMessage here   #
    # so we have a full audit trail.                                       #
    # ------------------------------------------------------------------ #
    messages: Annotated[list[BaseMessage], add]

    # ------------------------------------------------------------------ #
    # task_plan                                                            #
    # Set exclusively by planner_agent.  A list of human-readable step    #
    # strings, e.g. ["Clone repo", "Run pytest in Docker", "Open issue"]. #
    # Downstream agents read this to decide what to do.                   #
    # ------------------------------------------------------------------ #
    task_plan: list[str]

    # ------------------------------------------------------------------ #
    # github_context                                                       #
    # Written by github_agent.  Freely-shaped dict – common keys:         #
    #   repo_name, issue_url, pr_url, file_contents, operation_log        #
    # ------------------------------------------------------------------ #
    github_context: dict

    # ------------------------------------------------------------------ #
    # docker_output                                                        #
    # Written by docker_agent.  Always has exactly these three keys so    #
    # reviewer_agent can rely on their presence:                           #
    #   stdout    : str  – captured standard output                       #
    #   stderr    : str  – captured standard error                        #
    #   exit_code : int  – container exit code (0 = success)              #
    # ------------------------------------------------------------------ #
    docker_output: dict  # {stdout: str, stderr: str, exit_code: int}

    # ------------------------------------------------------------------ #
    # review_result                                                        #
    # A free-text summary written by reviewer_agent after it has read     #
    # docker_output and github_context.                                   #
    # ------------------------------------------------------------------ #
    review_result: str

    # ------------------------------------------------------------------ #
    # next                                                                 #
    # The routing key consumed by decide_next_node() in orchestrator.py.  #
    # reviewer_agent sets this to either:                                  #
    #   "end"   – pipeline succeeded; terminate                           #
    #   "retry" – something failed; loop back to planner                  #
    # ------------------------------------------------------------------ #
    next: str

    # ------------------------------------------------------------------ #
    # retries                                                              #
    # `Annotated[int, add]` makes this an auto-incrementing counter:      #
    # every time reviewer_agent returns {"retries": 1}, LangGraph ADDS    #
    # it to the running total instead of overwriting.  decide_next_node   #
    # uses this to cap the retry loop so the graph can never spin forever.#
    # ------------------------------------------------------------------ #
    retries: Annotated[int, add]
