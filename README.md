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
        ┌──────────────────┐      END
        │   fixer_agent    │  ← LLM patches failing code
        └────────┬─────────┘
                 └──► planner_agent (loops back to re-test)
```

| Agent | Role | Tech |
|-------|------|------|
| `planner_agent` | Breaks the task into steps | Groq LLM (llama-3.1-8b-instant) |
| `github_agent` | Connects to a repo, opens issues | PyGithub (deterministic) |
| `docker_agent` | Runs the test command, captures output | Docker container **or** subprocess |
| `reviewer_agent` | Judges results, routes end/retry | Groq LLM |
| `fixer_agent` | Patches failing source code, then retries | Groq LLM |

**Key LangGraph concepts demonstrated:** shared typed state with reducers,
parallel fan-out / fan-in (automatic join barrier), conditional edges, and a
retry cap to prevent infinite loops.

### Test execution: Docker or local

`docker_agent` supports two backends, selected by the `USE_DOCKER` env var:

- **`USE_DOCKER=true`** — bind-mounts the project into a fresh
  `python:3.12-slim` container, installs dependencies, and runs the tests in
  isolation. Real container-based execution.
- **`USE_DOCKER=false`** (default) — runs the test command directly via
  subprocess. Faster, no daemon needed.

If Docker is requested but the daemon isn't reachable, the agent
**automatically falls back to local** execution (it never crashes the run),
and every result records which backend ran via an `execution_mode` field.

### Self-healing (meaningful retries)

When tests fail, the reviewer routes to `fixer_agent` instead of blindly
re-running. The fixer reads the failing test output, looks at the offending
source file, asks the LLM for a corrected version, and writes it back — *then*
the pipeline loops back and re-tests against the patched code. This turns
"retry" into a genuine self-healing loop, capped by `MAX_RETRIES`.

For safety the fixer may only edit the single file named in `FIX_TARGET`
(an allowlist) — never the tests, so it can't "cheat" by weakening them.

**Try it:**

```bash
# 1. tell the fixer which file it may patch
#    (.env)  FIX_TARGET=sample_app.py
# 2. break it on purpose – change `add` in sample_app.py to `return a - b`
# 3. run the pipeline and watch it heal:
python main.py
#    docker_agent  -> exit_code=1 [FAIL]
#    reviewer      -> Decision: RETRY
#    fixer_agent   -> Patched sample_app.py
#    docker_agent  -> exit_code=0 [PASS]
#    reviewer      -> Decision: END
```

### Resilience

LLM calls in the planner, reviewer, and fixer are wrapped in error handling:
if the model is unavailable, the planner uses a fallback plan, the reviewer
decides deterministically from the test exit code, and the fixer no-ops — the
pipeline degrades gracefully instead of crashing.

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

## Testing

The project ships with a unit-test suite covering its core logic — routing
(retry-cap), LLM-output parsing, the command-runner contract, and the
docker_agent node — all fully offline (no API key or daemon required):

```bash
python -m pytest tests/ -v
```

| Test file | Covers |
|-----------|--------|
| `test_routing.py` | `decide_next_node` retry-cap / termination logic |
| `test_parsing.py` | planner plan-parsing & reviewer JSON-decision parsing |
| `test_local_tools.py` | `run_local_command` stdout/stderr/exit_code contract |
| `test_docker_agent.py` | docker_agent local-mode execution & output contract |
| `test_fixer.py` | fixer_agent code-fence extraction |

## Project structure

```
agents/
  planner_agent.py     # LLM task planning
  github_agent.py      # GitHub integration
  docker_agent.py      # test execution (Docker or local)
  reviewer_agent.py    # result review + routing
  fixer_agent.py       # self-healing: patches failing code
tools/
  local_tools.py       # @tool wrapper for running shell commands
  docker_tools.py      # @tool wrappers for Docker container execution
state.py               # shared AgentState schema
orchestrator.py        # builds the LangGraph graph
main.py                # CLI entry point + FastAPI app
sample_app.py          # demo module the fixer repairs
tests/                 # unit test suite
```

## Tech stack

LangGraph · LangChain · Groq · PyGithub · FastAPI · pytest · Pydantic
