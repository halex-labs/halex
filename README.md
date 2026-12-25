<p align="center">
  <img src="https://raw.githubusercontent.com/halex-labs/.github/main/assets/halex_banner.png" alt="HALEX banner: beer-mug mascot next to the HALEX wordmark" width="528">
</p>

<h1 align="center">HALEX</h1>

<p align="center">
  <a href="https://pypi.org/project/halex/"><img src="https://img.shields.io/pypi/v/halex" alt="PyPI version"></a>
  <a href="https://pypi.org/project/halex/"><img src="https://img.shields.io/pypi/pyversions/halex" alt="Python"></a>
  <a href="LICENSE.md"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <a href="https://github.com/agno-agi/agno"><img src="https://img.shields.io/badge/powered%20by-agno-8A2BE2" alt="Powered by agno"></a>
</p>

**Multi-agent framework with on-demand trained Expert Agents — no fine-tuning, no gradient updates.**

**HALEX (Human-Auditable Learned EXperts)** is a multi-agent system that dynamically trains and orchestrates specialized *Expert Agents* to solve complex, multi-step tasks. Experts are trained on-demand using **In-Context Reinforcement Learning (ICRL)** and persist across runs, accumulating refined strategies over time.

---

## <img src="https://raw.githubusercontent.com/halex-labs/.github/main/assets/mascot/png_768/07_thinking.png" alt="HALEX mascot thinking" width="40" align="center"> How It Works

HALEX decomposes any task into a four-stage pipeline:

```text
User Input
    │
    ▼
┌─────────────┐     ┌──────────────┐     ┌───────────────┐     ┌─────────────┐
│  Dispatcher │────▶│    Caster    │────▶│    Runtime    │────▶│  Assembler  │
│             │     │              │     │               │     │             │
│ Breaks task │     │ Assigns the  │     │ Executes all  │     │ Synthesizes │
│ into a DAG  │     │ right expert │     │ tasks in      │     │ outputs into│
│ of sub-tasks│     │ to each task │     │ parallel      │     │ final answer│
└─────────────┘     └──────────────┘     └───────────────┘     └─────────────┘
```

### Pipeline Stages

| Stage | Agent | Responsibility |
| --- | --- | --- |
| **Dispatch** | `DispatcherAgent` | Decomposes the user's request into an ordered, dependency-aware task graph |
| **Cast** | `CasterAgent` | Assigns the best-fit Expert Agent(s) to each sub-task; trains new experts on-demand |
| **Runtime** | `Runtime` | Resolves the task DAG topologically; runs independent tasks in parallel via a thread pool; injects each task's declared dependency outputs as context into its prompt |
| **Assemble** | `Assembler` | Collects all sub-agent outputs and synthesizes a single coherent final response |

### The Campus — Expert Training & Storage

The **Campus** is where Expert Agents are born. When the Caster determines no suitable expert exists for a sub-task, it calls `train_new_expert`, which:

1. **Generates a training curriculum** — a synthetic sequence of progressively harder tasks tailored to the required domain
2. **Runs ICRL training** via [FastICRL](https://github.com/makoeta/FastICRL) — the agent iterates through tasks using an explore/exploit loop guided by reward signals
3. **Distills a strategy** — the agent's learned strategy is saved alongside its experience buffer as a `.yaml` file in the expert save directory

Saved experts are loaded automatically on future runs, so the pool of available specialists grows over time.

### Expert Assignment Modes

The `CasterAgent` supports two modes:

- **Single-Expert Mode** — assigns exactly one highly specialized expert per task
- **Multi-Expert Mode (MoE)** — assigns a thematically relevant general expert as coordinator plus one or more specialists per sub-task, following a Mixture-of-Experts architecture

### Decision Models (Jev / Kev)

The Caster and the Reward agent can be replaced by a *decision model* — a classifier that returns a probability per option instead of free-form text. HALEX talks to any server implementing the TypeSafe System One API (`POST /v1/systemone`): [Jev](https://docs.typesafe.ai/introduction) or a local [Kev](https://github.com/jaredpalmer/kev) server.

```python
from halex import HALEX
from halex.decision import DecisionModel

jev = DecisionModel(model="jev-1.14.0")          # reads TYPESAFE_API_KEY
# kev = DecisionModel(model="kev-latest", base_url="http://127.0.0.1:8009")

pipeline = HALEX(
    model=model,
    global_task="Write poems.",
    expert_save_dir="./experts",
    caster="decision",      # "llm" (default) | "decision"
    reward="decision",      # "llm" (default) | "llm_criteria" | "decision"
    decision_model=jev,
    fit_threshold=0.5,      # min P(fit) to reuse an expert
)
```

- **Caster** (`caster="decision"`): for every sub-task, the decision model answers one yes/no question per existing expert ("does this expert fit?") in a single call. Experts at or above `fit_threshold` are assigned (best one in single mode, all fitting ones up to `max_experts_per_task` in multi mode). If none fits, or the pool is empty, the LLM only specifies the new expert, which the Campus then trains. Sub-tasks are routed in order, so a freshly trained expert is a candidate for the following sub-tasks.
- **Reward** (`reward="decision"`): the Campus now generates 3–5 evaluation criteria with every practice task. Each attempt is scored with one yes/no question per criterion plus one overall question; the reward is the mean P(yes) scaled to 0–10. `reward="llm_criteria"` gives the LLM reward agent the same criteria (ablation baseline).
- **Logging for evaluation**: `output.metadata["routing_decisions"]` holds the per-expert probabilities of every routing decision, `pipeline.campus.reward_records` the per-criterion probabilities of every graded attempt, and `decision_model.call_log` latency, input tokens and model version per call.

---

## <img src="https://raw.githubusercontent.com/halex-labs/.github/main/assets/mascot/png_768/23_package.png" alt="HALEX mascot holding a package" width="40" align="center"> Installation

Requires Python ≥ 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/FastICLE/FastICLE.git
cd FastICLE
make install        # runtime dependencies only
make install-dev    # + test dependencies (pytest, openai test client)
```

Copy the environment template and fill in your API key:

```bash
cp .env.example .env
```

```env
# .env
OPENAI_API_KEY=sk-...
```

---

## <img src="https://raw.githubusercontent.com/halex-labs/.github/main/assets/mascot/png_768/04_wave.png" alt="HALEX mascot waving" width="40" align="center"> Quick Start

```python
from agno.models.openai import OpenAIChat
from halex import HALEX

model = OpenAIChat(id="gpt-4o")

pipeline = HALEX(
    model=model,
    global_task="Write poems.",
    expert_save_dir="./experts",
    multi_expert_mode=True,
)

result = pipeline.run("Write three poems: one about black holes, one about the deep ocean, and one about autumn.")
print(result.content)
```

On the first run the Caster will train any missing experts before executing. Missing experts are trained in parallel; pass `max_parallel_training=N` to `HALEX(...)` to cap how many train at once (e.g. to stay within rate limits). On subsequent runs, saved experts are reused immediately.

### Verbose Mode

Pass `verbose=True` to log every pipeline step — dispatched task graph, expert assignments, per-task runtime outputs, expert training, and the final synthesis — to the console **and** a log file:

```python
pipeline = HALEX(..., verbose=True)                       # logs to console + ./halex.log
pipeline = HALEX(..., verbose=True, log_file="run.log")   # custom log file
pipeline = HALEX(..., verbose=True, log_file=None)        # console only
```

Step summaries are logged at `INFO`; full step contents (system prompts — including each expert's learned strategy and experience buffer —, input prompts, task outputs, final answer) at `DEBUG`. Outside the pipeline you can enable the same logging directly:

```python
from halex.log_setup import enable_verbose_logging

enable_verbose_logging("halex.log")
```

---

## <img src="https://raw.githubusercontent.com/halex-labs/.github/main/assets/mascot/png_768/22_clipboard.png" alt="HALEX mascot holding a clipboard" width="40" align="center"> Project Structure

```text
src/halex/
├── __init__.py           # Top-level HALEX workflow (exports HALEX)
├── dispatcher/           # Decomposes input into a task graph
├── caster/               # Expert assignment & on-demand training
├── decision/             # Decision-model client (Jev/Kev), routing, reward agents
├── campus/               # Expert training via ICRL
│   └── models/           # ExpertConfig, TrainingTaskList
├── runtime/              # Parallel task execution engine
├── assembler/            # Output synthesis
└── models/               # Shared task models (DAG nodes)
tests/
├── data/                 # Example saved expert YAML files
└── {component}/          # Per-component test suites
```

---

## <img src="https://raw.githubusercontent.com/halex-labs/.github/main/assets/mascot/png_768/21_juggle.png" alt="HALEX mascot juggling" width="40" align="center"> Dependencies

| Package | Role |
| --- | --- |
| [`agno`](https://github.com/agno-agi/agno) | Agent, Team, and Workflow orchestration |
| [`fasticrl`](https://github.com/makoeta/FastICRL) | In-Context Reinforcement Learning engine |
| `openai` | LLM backend |
| `httpx` | Decision model (System One API) client |
| `pydantic` | Structured outputs and data models |
| `python-dotenv` | Environment configuration |

---

## <img src="https://raw.githubusercontent.com/halex-labs/.github/main/assets/mascot/png_768/11_success.png" alt="HALEX mascot celebrating success" width="40" align="center"> Running Tests

```bash
make test          # unit tests only (no API calls)
make test-api      # full suite including live API calls
```

Tests require `make install-dev` to be run first.
