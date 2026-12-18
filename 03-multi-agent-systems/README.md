# Week 3 - Multi-Agent Systems

## Day 15: Supervisor architecture

The Day 15 exercise in `src/multi_agent/` demonstrates a centralized
supervisor topology using LangGraph:

1. A router receives the user question and the registered agent names.
2. Its Pydantic-validated plan assigns a task to one or more specialists.
3. LangGraph fans the assignments out to specialist nodes. Specialists can run
   in parallel and return structured findings.
4. An aggregation node combines the findings into a decision-support response.

The graph is model-agnostic: `SupervisorRouter` and each specialist are
injected, so the topology can be tested without API keys. The included
`DemoRouter` uses fixed assignments to keep the first exercise runnable.
Later days can replace this router with an LLM-backed planner and expand the
finding/verification protocol without changing the graph topology.

The runnable demo is in `scripts/day15_supervisor_demo.py`. Run it from the
repository root:

```powershell
$env:PYTHONPATH = "03-multi-agent-systems"
python 03-multi-agent-systems\scripts\day15_supervisor_demo.py
```

Run the Day 15 tests:

```powershell
python -m pytest 03-multi-agent-systems\tests
```

## Day 16: Stateful graphs and shared state

Day 15 showed *who* the supervisor calls. Day 16 focuses on *how work moves
through a graph*: each node receives the current shared state, returns only
its updates, and LangGraph merges those updates before running the next node.
The implementation is in `src/multi_agent/stateful.py`.

### The graph we are building

```text
START -> plan -> research -> verify
                            |      |
                insufficient      sufficient or out of rounds
                and rounds left    |
                    |              v
                    +---> plan   finalize -> END
```

This is a directed graph. It is not a DAG because the `verify -> plan` edge can
cycle. The cycle is intentional: verification identifies an evidence gap, and
the planner turns that gap into the next research task. The graph has a
termination condition: it exits when evidence is sufficient or when
`max_research_rounds` is reached.

### Read the implementation from the state outward

`StatefulAnalysisState` is a `TypedDict`, which describes the keys and value
types that nodes are allowed to read and update:

- `question` and `max_research_rounds` are input data.
- `research_rounds` counts completed researcher runs.
- `current_tasks` is the plan for the current run.
- `verification` is the latest verifier decision.
- `answer` is written by the final node.
- `plans` and `findings` are histories shared across graph iterations.

The history fields use `Annotated[..., operator.add]`. That metadata tells
LangGraph to combine updates by addition rather than replace the previous
value. For example, each planner update contributes a one-element list of
tasks to `plans`; each researcher update contributes newly returned findings
to `findings`. Ordinary fields such as `current_tasks` have no reducer, so
their latest node update replaces the previous value. This distinction is the
core of shared state management: decide deliberately whether a field is
current state or accumulated history.

### What each node does

1. **`plan`** checks whether this is the first iteration. Initially it creates
   a task from the question. On a later iteration it turns each verifier gap
   into a follow-up task. The node returns only `current_tasks` and `plans`;
   it does not rebuild or return the whole state.
2. **`research`** calls the injected `Researcher` with the question, current
   tasks, and findings collected so far. It validates each returned item as a
   `ResearchFinding`, appends the new findings via the reducer, and increments
   `research_rounds`.
3. **`verify`** gives the *accumulated* findings to the injected `Verifier`.
   It validates the result as `VerificationResult` and writes it into shared
   state.
4. **`choose_next_step`** is a conditional router. It returns `"plan"` when
   more research is needed and rounds remain; otherwise it returns
   `"finalize"`.
5. **`finalize`** creates a response that makes insufficiency explicit. It
   does not claim that evidence is sufficient merely because the round limit
   was reached.

`Researcher` and `Verifier` are `Protocol`s: they document the methods the
graph expects, without coupling the graph to a specific LLM or external
service. The Day 16 demo uses deterministic implementations, so you can run
and test the graph without credentials. A production verifier would need a
carefully designed evidence policy; the demo verifier is only a way to make
the state transitions visible.

### Run the Day 16 demo

From the repository root, run the script in `scripts/`:

```powershell
$env:PYTHONPATH = "03-multi-agent-systems"
python 03-multi-agent-systems\scripts\day16_stateful_demo.py
```

The first verification reports a gap. The conditional edge returns control to
`plan`, and the second task is based on that gap. The next research run adds
another finding rather than deleting the first. Verification then succeeds,
and the graph finalizes.

To see the bounded-failure path, change the demo verifier so that it always
returns `sufficient=False`; the graph will still stop at the configured round
limit and the final answer will say the evidence remains insufficient.

Run the tests for both days:

```powershell
python -m pytest 03-multi-agent-systems\tests
```

The Day 16 tests check the important behaviors rather than graph internals:
follow-up tasks are based on verifier gaps, findings are preserved across
iterations, sufficient evidence ends the loop, and the round limit prevents
unbounded retries.
