# Multi-Agent Orchestration System

A multi-agent pipeline built with **LangGraph** that coordinates four specialized
AI agents to plan a task, interact with GitHub, run a test suite, and review the
results — automatically deciding whether to finish or retry.

## What it does

Given a task like *"Run the test suite and open a GitHub issue if any tests fail,"*
the system:

1. **Plans** the work into concrete steps (LLM-powered)
2. **Connects to GitHub** and optionally opens an issue
3. **Runs the test suite** locally and captures pass/fail
4. **Reviews** the results and decides: finish (`END`) or retry

## Architecture

```
                    ┌──────────────────┐
                    │  planner_agent   │  ← entry point (LLM)
                    └────────┬─────────┘
                   fan-out   │   fan-out
           ┌─────────────────┴─────────────────┐
           ▼                                   ▼
 ┌──────────────────┐               ┌──────────────────┐
 │  github_agent    │               │  docker_agent    │
 │  (PyGithub)      │               │  (runs pytest)   │
 └────────┬─────────┘               └────────┬─────────┘
          │            fan-in (join)         │
          └─────────────────┬────────────────┘
                            ▼
                 ┌──────────────────┐
                 │  reviewer_agent  │  ← LLM decides end / retry
                 └────────┬─────────┘
                  ┌────────┴────────┐
              retry              end
                 ▼                 ▼
          planner_agent           END
```

| Agent | Role | Tech |
|-------|------|------|
| `planner_agent` | Breaks the task into steps | Groq LLM (llama-3.1-8b-instant) |
| `github_agent` | Connects to a repo, opens issues | PyGithub (deterministic) |
| `docker_agent` | Runs the test command, captures output | subprocess |
| `reviewer_agent` | Judges results, routes end/retry | Groq LLM |

**Key LangGraph concepts demonstrated:** shared typed state with reducers,
parallel fan-out / fan-in (automatic join barrier), conditional edges, and a
retry cap to prevent infinite loops.

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt

# Copy the template and fill in your own keys
copy .env.example .env       # Windows
```

Fill `.env` with your `GROQ_API_KEY`, `GITHUB_TOKEN`, and `GITHUB_REPO`.

## Usage

```bash
# Run the default task
python main.py

# Run a custom task
python main.py "Run the test suite and report results"

# Run as an HTTP API, then open http://localhost:8000/docs
uvicorn main:app --reload
```

## Project structure

```
agents/
  planner_agent.py     # LLM task planning
  github_agent.py      # GitHub integration
  docker_agent.py      # test execution
  reviewer_agent.py    # result review + routing
tools/
  local_tools.py       # @tool wrapper for running shell commands
state.py               # shared AgentState schema
orchestrator.py        # builds the LangGraph graph
main.py                # CLI entry point + FastAPI app
tests/                 # sample test suite
```

## Tech stack

LangGraph · LangChain · Groq · PyGithub · FastAPI · pytest · Pydantic
