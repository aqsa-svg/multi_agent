# Self-Healing Multi-Agent System

**When the tests fail, it reads the failure, patches the code, and runs them again — up to three times — instead of just reporting the error.**

A multi-agent pipeline built with **LangGraph** that coordinates five specialized
AI agents to plan a task, interact with GitHub, run a test suite, review the
results, and — when they fail — repair the code and loop back to re-test.

<!-- SCREENSHOT: terminal showing a full retry cycle (FAIL -> fixer -> PASS).
     Replace with: ![retry cycle](docs/screenshot-retry.png) -->
> 📸 *Screenshot placeholder — terminal trace of one retry cycle: `exit_code=1` → fixer patches → `exit_code=0`.*

> **No hosted demo** — this drives your local Docker daemon and your own GitHub repo, so it runs locally. The full test suite, however, runs with **no keys and no daemon**: `pytest tests/` → 30 passing. See [Results](#results).

## What it does

Given a task like *"Run the test suite and open a GitHub issue if any tests fail,"*
the system:

1. **Plans** the work into concrete steps (LLM-powered)
2. **Connects to GitHub** and optionally opens an issue — in parallel with step 3
3. **Runs the test suite** in Docker or a subprocess and captures pass/fail
4. **Reviews** both results together and decides: finish (`END`) or retry
5. **Fixes** the failing source file and loops back to step 1 — up to `MAX_RETRIES` times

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
if the model is unavailable the planner uses a fallback plan, the reviewer's
`decision` stays at its initialised value `"end"` (so a mangled reply
terminates the run rather than looping forever), and the fixer no-ops — the
pipeline degrades gracefully instead of crashing. Note the direction of that
bias: on reviewer failure the run *stops*, it does not retry.

## Results

Measured on this repo at current HEAD, Python 3.11.0 in a clean venv.

| Measured | Value | Reproduce |
|---|---|---|
| Test suite | **30 passing**, 7 files, 9.6s | `pytest tests/ -q` |
| Runs with no credentials | yes — no `GROQ_API_KEY`, no `GITHUB_TOKEN`, no Docker daemon | as above |
| Graph compiles cold | yes, with all keys unset | `python -c "from orchestrator import build_graph; build_graph()"` |
| Graph topology | **5 nodes**, 6 static edges, 2 conditional | `build_graph().get_graph()` |
| Retry cap | `MAX_RETRIES = 3` (env-overridable) | `orchestrator.py` |
| Source size | 1,853 lines Python incl. tests | `wc -l` |
| Clean install | succeeds on Python 3.11 | `pip install -r requirements.txt` |

Verified graph topology — the fan-out, fan-in, and the closed retry loop:

```
__start__      -> planner_agent
planner_agent  -> github_agent      (fan-out, branch 1)
planner_agent  -> docker_agent      (fan-out, branch 2)
github_agent   -> reviewer_agent    (fan-in; LangGraph waits for both)
docker_agent   -> reviewer_agent    (fan-in)
reviewer_agent -> fixer_agent       (CONDITIONAL: retry & retries < 3)
reviewer_agent -> __end__           (CONDITIONAL: pass, or budget spent)
fixer_agent    -> planner_agent     (loop closes)
```

**Not measured — needs a `GROQ_API_KEY`:**

- **[TODO] End-to-end retry success rate.** The self-healing claim is currently demonstrated by one scripted example, not a statistic. *To measure:* seed `sample_app.py` with N distinct deliberate bugs (off-by-one, wrong operator, bad type, missing guard), run the pipeline against each, and report how many reach `exit_code=0` within the 3-retry budget, plus the mean number of retries used. That number is the whole thesis of the repo.
- **[TODO] Mean wall-clock per run**, split between LLM latency and test execution.

## Setup

Verified from a clean venv on Python 3.11.0:

```bash
python -m venv venv
venv\Scripts\activate        # Windows;  source venv/bin/activate on macOS/Linux
pip install -r requirements.txt

# The test suite runs right here — no keys needed
python -m pytest tests/ -q   # 30 passed

# For live runs only, copy the template and fill in your keys
copy .env.example .env       # Windows
```

Fill `.env` with your `GROQ_API_KEY`, `GITHUB_TOKEN`, and `GITHUB_REPO`. Optional:
`USE_DOCKER` (default `false`), `TEST_COMMAND`, `MAX_RETRIES` (default `3`), and
**`FIX_TARGET`** — the one file the fixer is allowed to patch, e.g. `FIX_TARGET=sample_app.py`.
Leave `FIX_TARGET` unset and the fixer no-ops, so the self-healing loop stays off.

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

| Test file | Tests | Covers |
|-----------|------:|--------|
| `test_parsing.py` | 10 | planner plan-parsing & reviewer JSON-decision parsing |
| `test_routing.py` | 5 | `decide_next_node` retry-cap / termination logic |
| `test_local_tools.py` | 4 | `run_local_command` stdout/stderr/exit_code contract |
| `test_fixer.py` | 4 | fixer_agent code-fence extraction |
| `test_docker_agent.py` | 3 | docker_agent local-mode execution & output contract |
| `test_app.py` | 2 | FastAPI app surface |
| `test_sample.py` | 2 | the `sample_app.py` module the fixer repairs |
| **Total** | **30** | all offline — no API key, no Docker daemon |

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

LangGraph · LangChain · Groq (`llama-3.1-8b-instant`) · PyGithub · Docker SDK · FastAPI · pytest · Pydantic

## Design decisions and tradeoffs

**The retry budget lives in the state schema, not in the agents.** `state.py` declares `retries: Annotated[int, add]`, so LangGraph's reducer increments it whenever the reviewer returns `{"retries": 1}`. No agent tracks its own attempt count and no agent can accidentally reset it, which is what makes "the graph can never spin forever" a structural property rather than a convention. The cost is that the counter is global to a run — you can't budget retries per failure type.

**Routing fails safe toward stopping, not retrying.** The reviewer prompt tells the model to route on the container `exit_code` (0 → `end`, non-zero → `retry`), but the code's actual guarantee is narrower and more important: `decision` is initialised to `"end"` and any unparseable or out-of-vocabulary model reply leaves it there. A malformed JSON response therefore terminates the run rather than looping. That's the right bias — an infinite retry loop burns money and a premature stop doesn't — but it does mean a genuine failure can be reported as success if the reviewer's reply is mangled.

**The fixer may only write to one explicitly named file — never the tests.** `FIX_TARGET` names the single file the fixer is allowed to rewrite. An LLM asked to "make the tests pass" will happily weaken the assertions instead, producing a green run and a broken program; confining writes to one declared source file makes that failure mode unreachable rather than merely discouraged. Two consequences worth stating plainly: a genuinely wrong test stays wrong and burns the whole retry budget, and **if `FIX_TARGET` is unset the fixer no-ops entirely** — self-healing is opt-in, not on by default.

**Docker is optional and off by default.** `USE_DOCKER=false` runs tests via subprocess, so the repo is runnable by anyone who clones it; `USE_DOCKER=true` gets container isolation. If Docker is requested but unreachable the agent falls back rather than failing. Convenience over isolation as the default — deliberate, since the common case is a reviewer trying the repo.

**Groq `llama-3.1-8b-instant` over a frontier model.** A small fast model is enough for plan decomposition and a pass/fail routing decision, and the latency matters because a single run makes several sequential LLM calls. It is *not* obviously enough for the fixer, which has to write a correct patch — that's the weakest link in the chain and the first thing I'd upgrade.

## Known limitations

- **The self-healing claim is illustrated, not measured.** One worked example is documented; there's no success-rate statistic across a set of seeded bugs. See the first `[TODO]` in [Results](#results).
- **The fixer's patch quality is the bottleneck.** An 8B model writing repairs will fail on anything beyond simple, localized bugs. With `MAX_RETRIES = 3` a hard bug just exhausts the budget.
- **Self-healing is opt-in.** With `FIX_TARGET` unset the fixer no-ops and a retry just re-runs the same failing tests. The headline behaviour requires one line of config.
- **No loop-detection beyond the counter.** The fixer can propose the same failing patch three times and the graph will dutifully re-test it; nothing compares successive patches for progress.
- **Retries are counted globally**, not per failure mode, so one stubborn test can consume the entire budget for a run.
- **The subprocess default gives no isolation.** With `USE_DOCKER=false` the fixer's patches and the test command run directly on the host, against your working tree.
- **GitHub integration is write-capable.** `github_agent` can open issues on the configured repo; point `GITHUB_REPO` at a scratch repo before experimenting.
- **Single task per invocation.** There's no queue, no concurrency, and no persistence of run history across invocations.
