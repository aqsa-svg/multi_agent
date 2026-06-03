"""
orchestrator.py
----------------
Assembles the four agent nodes into a LangGraph StateGraph and compiles it
into a runnable graph object.

Graph topology (ASCII):

                     ┌──────────────────┐
                     │  planner_agent   │  ← entry point
                     └────────┬─────────┘
                    fan-out   │   fan-out
            ┌─────────────────┼─────────────────┐
            ▼                                   ▼
  ┌──────────────────┐               ┌──────────────────┐
  │  github_agent    │               │  docker_agent    │
  └────────┬─────────┘               └────────┬─────────┘
            │  fan-in (join)                   │
            └─────────────────┬────────────────┘
                              ▼
                   ┌──────────────────┐
                   │  reviewer_agent  │
                   └────────┬─────────┘
                   conditional_edge
                   ┌─────────┴──────────┐
              next="retry"         next="end"
                   ▼                    ▼
           planner_agent              END

Key LangGraph concepts illustrated here:
  - fan-out  : multiple add_edge() calls from one source create parallel branches
  - fan-in   : multiple add_edge() calls *to* one target; LangGraph waits for all
               incoming branches before scheduling the target node
  - conditional_edge : decide_next_node() inspects state["next"] and returns
                        the string name of the next node (or END sentinel)
  - END      : imported from langgraph.graph; terminates the graph run
"""

from __future__ import annotations

import os

from langgraph.graph import END, StateGraph

from agents.docker_agent import docker_agent
from agents.fixer_agent import fixer_agent
from agents.github_agent import github_agent
from agents.planner_agent import planner_agent
from agents.reviewer_agent import reviewer_agent
from state import AgentState


# Maximum number of reviewer passes before we force the graph to stop.
# Each full loop (planner → agents → reviewer) increments state["retries"].
# Because the retry path now runs fixer_agent (which patches the failing
# source before re-running the tests), retrying actually changes behaviour –
# so a cap of 3 gives the self-healing loop a few attempts to converge while
# still guaranteeing the graph can never spin forever.
# Override with the MAX_RETRIES env var.
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))


# --------------------------------------------------------------------------- #
# Routing function consumed by add_conditional_edges                           #
# --------------------------------------------------------------------------- #

def decide_next_node(state: AgentState) -> str:
    """
    Read state["next"] and return the name of the node to route to.

    LangGraph calls this function after reviewer_agent completes.  The return
    value must be a key in the `path_map` dict passed to add_conditional_edges
    (or the END sentinel string).

    Routing logic:
      "retry" AND retries < MAX_RETRIES → "fixer_agent"  (patch code, re-run)
      otherwise                          → END           (terminate the graph)
    """
    routing_key = state.get("next", "end")
    retries = state.get("retries", 0)

    if routing_key == "retry" and retries < MAX_RETRIES:
        # Still under the retry budget → route to fixer_agent, which patches
        # the failing code before the pipeline loops back to the planner.
        print(f">>> decide_next_node: retry {retries}/{MAX_RETRIES} → fixer_agent", flush=True)
        return "fixer_agent"

    # Either the run succeeded, or we've exhausted the retry budget → stop.
    print(f">>> decide_next_node: ending (next={routing_key}, retries={retries})", flush=True)
    return END


# --------------------------------------------------------------------------- #
# Graph construction                                                           #
# --------------------------------------------------------------------------- #

def build_graph() -> StateGraph:
    """
    Construct and return the compiled LangGraph StateGraph.

    The compiled graph is a Runnable – it can be invoked with `.invoke()`,
    `.stream()`, or `.astream()`.
    """
    # Initialise the graph with our shared state schema.
    # LangGraph uses AgentState to validate partial updates returned by nodes.
    builder = StateGraph(AgentState)

    # ------------------------------------------------------------------ #
    # Register the four agent nodes.                                       #
    # Each node is a plain Python function: (AgentState) -> dict           #
    # The string name is used in edge definitions and in routing functions.#
    # ------------------------------------------------------------------ #
    builder.add_node("planner_agent", planner_agent)
    builder.add_node("github_agent", github_agent)
    builder.add_node("docker_agent", docker_agent)
    builder.add_node("reviewer_agent", reviewer_agent)
    builder.add_node("fixer_agent", fixer_agent)

    # ------------------------------------------------------------------ #
    # Entry point                                                          #
    # set_entry_point adds an implicit edge from the START sentinel to     #
    # planner_agent.  This is the first node executed on graph.invoke().  #
    # ------------------------------------------------------------------ #
    builder.set_entry_point("planner_agent")

    # ------------------------------------------------------------------ #
    # Fan-out edges: planner → github_agent  AND  planner → docker_agent  #
    #                                                                      #
    # Adding two add_edge() calls from the SAME source node tells          #
    # LangGraph to schedule BOTH target nodes in the same "super-step".   #
    # They run concurrently (or pseudo-concurrently depending on the       #
    # executor) and their partial state updates are merged automatically.  #
    # ------------------------------------------------------------------ #
    builder.add_edge("planner_agent", "github_agent")   # branch 1
    builder.add_edge("planner_agent", "docker_agent")   # branch 2

    # ------------------------------------------------------------------ #
    # Fan-in edges: github_agent → reviewer  AND  docker_agent → reviewer #
    #                                                                      #
    # LangGraph tracks in-degrees.  reviewer_agent has two incoming edges  #
    # so it is only scheduled *after both* parallel branches have finished. #
    # This is the automatic join / barrier behaviour.                      #
    # ------------------------------------------------------------------ #
    builder.add_edge("github_agent", "reviewer_agent")
    builder.add_edge("docker_agent", "reviewer_agent")

    # ------------------------------------------------------------------ #
    # Conditional edge from reviewer_agent                                 #
    #                                                                      #
    # add_conditional_edges(source, router_fn, path_map) wires the output #
    # of router_fn to the keys in path_map:                               #
    #   router_fn returns "planner_agent" → loop back                     #
    #   router_fn returns END             → terminate                     #
    # ------------------------------------------------------------------ #
    builder.add_conditional_edges(
        "reviewer_agent",       # source node
        decide_next_node,       # callable that inspects state and returns a key
        {
            # path_map: router return value → node name (or END)
            "fixer_agent": "fixer_agent",  # retry path → patch code first
            END: END,                       # success / give-up path
        },
    )

    # After the fixer patches the failing source, loop back to the planner so
    # the full pipeline (plan → github ∥ docker → review) re-runs against the
    # corrected code.  This is what turns "retry" into genuine self-healing.
    builder.add_edge("fixer_agent", "planner_agent")

    # compile() validates the graph structure (no orphan nodes, no missing
    # edges) and returns an optimised Runnable ready for invocation.
    return builder.compile()


# Singleton compiled graph – imported by main.py and the FastAPI server.
graph = build_graph()
