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
uv run python 03-multi-agent-systems\scripts\day15_supervisor_demo.py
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
uv run python 03-multi-agent-systems\scripts\day16_stateful_demo.py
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

## Day 17: Inter-agent messages with Redis Streams

Days 15 and 16 run agents as in-process functions and LangGraph nodes. Day 17
introduces a message bus: agents exchange serialized messages through Redis
instead of calling each other directly. The implementation is
`src/multi_agent/message_bus.py`; the runnable example is
`scripts/day17_message_bus_demo.py`.

### Topology and message flow

```text
                  Redis
Supervisor ──XADD──> researcher inbox stream
                         │
                         └── XREADGROUP ──> Researcher worker
Supervisor <──XREADGROUP── supervisor inbox stream <──XADD── Researcher
```

The bus creates one Redis Stream per recipient, such as
`multiagent:inbox:researcher`. The `recipient` field selects the stream; the
agent only needs to know the message contract and Redis connection, not the
implementation or process address of another agent. The Day 17 exercise is a
standalone transport example: it does not yet replace the in-process calls in
the Day 15 supervisor or Day 16 graph.

### Message envelope

`AgentMessage` is the explicit communication protocol. Each message contains:

- `message_id`: a unique ID for identifying or deduplicating the message.
- `task_id`: the larger unit of work this message belongs to, which lets a
  reply be correlated with the task that triggered it.
- `sender` and `recipient`: routing identities.
- `message_type`: one of `task`, `result`, `status`, or `error`.
- `payload`: the type-specific content.
- `created_at`: a UTC timestamp for tracing and diagnostics.

Pydantic validates the envelope before publishing and after consuming. A
malformed stored event raises an error and is not acknowledged, rather than
being silently dropped. In a real deployment, keep payloads bounded and avoid
putting secrets or unnecessary personal data in stream entries.

### Redis Streams concepts in the implementation

1. **`XADD` publishes.** `publish()` serializes the Pydantic message and appends
   it to the recipient's stream. Redis assigns a stream ID (for example,
   `1712345678901-0`) that orders entries and is returned to the caller.
2. **A consumer group tracks work.** `ensure_consumer_group()` creates the
   recipient's group with `MKSTREAM`, so the stream can be created on first
   use. Repeated setup ignores only Redis's specific `BUSYGROUP` response;
   other Redis errors still surface.
3. **`XREADGROUP` delivers new entries.** `consume()` uses the special `>`
   cursor to ask for entries that have not yet been delivered to this group.
   `count` limits a batch and `block_ms` lets a worker wait asynchronously for
   new work instead of repeatedly polling. Set `block_ms=None` for a
   non-blocking read. Zero is rejected because Redis interprets `BLOCK 0` as
   “wait forever,” not “do not wait.”
4. **`XACK` completes work.** A delivery includes its stream ID. The worker
   acknowledges that ID only after handling succeeds. `acknowledge()` returns
   `False` if the entry was not pending (for example, it was already acked).

The consumer group is named `agents`, and each recipient has its own stream
and group. Multiple processes using the *same* recipient group are competing
consumers: Redis distributes entries among them, it does not broadcast every
entry to each process. For broadcast semantics, create a separate consumer
group per independent subscriber.

### Delivery semantics and limitations

Acknowledgement is not exactly-once processing. If a worker handles a message
but crashes before `XACK`, the entry remains pending; if it is retried, the
work may happen twice. Handlers should therefore be idempotent, often by
recording processed `message_id` values. If a worker crashes after receiving
an entry, another worker must explicitly reclaim pending entries (for example,
with `XAUTOCLAIM`); this first lesson's `consume()` reads new entries only and
does not implement pending-entry recovery or a dead-letter stream.

This example also does not trim streams. Production systems need an intentional
retention and pending-message recovery policy: trimming old entries without
considering pending work can make recovery difficult. Redis Streams provide
ordered persisted entries and consumer-group bookkeeping, but durability and
availability still depend on Redis persistence, replication, and operational
configuration.

`async` here means Redis network waits yield control to Python's event loop; it
does not itself make an agent's CPU work parallel. Separate worker processes
can consume concurrently through the consumer group.

### Run the demo

Start the repository's Redis service, then from the repository root run:

```powershell
docker compose up -d redis
```

The root Compose file requires the project's `POSTGRES_PASSWORD` and
`NEO4J_PASSWORD` environment values even when starting only Redis.

```powershell
uv run python 03-multi-agent-systems\scripts\day17_message_bus_demo.py
```

The default connection is `redis://localhost:6379/0`. Set `REDIS_URL` to use a
different Redis instance. The demo sends a task from the supervisor to the
researcher, reads and acknowledges it, sends a result back, and reads and
acknowledges the reply. The script closes its Redis client even if an operation
fails.

The unit tests use a small fake Redis client to exercise routing, group setup,
message validation, and acknowledgement without needing a running Redis
server. Run all current multi-agent lessons with:

```powershell
python -m pytest 03-multi-agent-systems\tests
```

## Day 18: Dynamic task allocation and worker bidding

Day 18 asks a different question from the previous lessons: after receiving a
large objective, how do we break it into work, respect task dependencies, and
choose an appropriate worker for each task? The implementation is
`src/multi_agent/allocation.py`; the runnable lesson is
`scripts/day18_dynamic_allocation_demo.py`.

### The planner-worker graph

```text
START -> plan -> allocate -> capable worker nodes
                       ^             |
                       +-------------+
                       |
                  all tasks done
                       v
                   finalize -> END
```

The graph has four kinds of nodes:

- **`plan`** asks the injected `TaskPlanner` to turn the objective into a
  `TaskPlan`. The plan is a DAG: each task has an ID, a description, required
  capabilities, a priority, and zero or more dependency IDs.
- **`allocate`** finds tasks whose dependencies have all completed. It gathers
  bids from currently eligible workers, chooses a worker for each ready task,
  and records those assignments.
- **Worker nodes** execute the assigned task and return a `TaskResult`. Each
  worker node is registered with LangGraph under its `worker_id`; LangGraph's
  `Send` API routes each individual assignment to the chosen worker node.
  Several ready tasks can be sent in the same graph step, so independent work
  can run concurrently.
- **`finalize`** orders results by the planner's task order and creates the
  final response after all tasks have completed.

After worker results are merged into shared state, the graph returns to
`allocate`. That node can now see which tasks completed and which dependent
tasks have become ready. The loop ends when the number of results matches the
number of planned tasks. `TaskPlan` validates unique IDs, known dependencies,
and acyclic dependencies before any worker runs; this prevents a malformed
plan from creating a scheduler loop that can never make progress.

### How the allocation decision works

Each `WorkerProfile` advertises capabilities with a proficiency level from 1
to 5 and a `max_concurrency`. A worker is eligible only when it has *all* the
capabilities required by a task and has capacity left in the current dispatch
batch. If no worker can cover a task, the workflow raises an explicit error
instead of silently skipping the work.

For each ready task, eligible workers submit a simple, locally computed bid:

```text
bid = mean(proficiency for required capabilities)
      - 0.25 * (already assigned in this batch / max_concurrency)
```

Higher proficiency raises a bid; assigning another task in the same batch
lowers it. The scheduler processes higher-priority tasks first, then selects
the highest bid, breaking ties by worker ID for repeatable results. The
selected score and a human-readable rationale are kept in each
`TaskAssignment`, so the demo can show *why* a worker was selected.

This is a deliberately small **centralized bidding** example, not a market or
a negotiation between autonomous worker models. The workers advertise static
capability metadata; the allocator computes their bids. Later, workers could
quote dynamic cost, latency, or availability, but those signals need clear
units and trust rules before they should affect assignment.

### State and dependency hand-off

The graph state keeps the objective and plan, current dispatch batch, prior
assignments, completed results, and final answer. `assignments` and `results`
use `operator.add` reducers, so each scheduler/worker update is appended to
history. Current assignments are replaced each time allocation runs.

When a task becomes ready, its `TaskAssignment` includes the results of its
declared prerequisites. A worker therefore receives the context it needs
without having to query global state or call the previous worker directly.
The demo's `research -> analyze -> recommend` chain makes this explicit:
research completes first, its result is passed to analysis, and that result is
then passed to the recommendation worker.

The example planner is deterministic so the lesson runs without model
credentials. A model-backed planner can implement `TaskPlanner`, but its
generated plan must still pass the same structural validation. The demo
workers are also simple functions; real workers can call tools or models
behind the same async interface.

### Run the Day 18 demo

From the repository root:

```powershell
uv run python 03-multi-agent-systems\scripts\day18_dynamic_allocation_demo.py
```

The script prints the workers the planner can see, then each selected worker,
bid score, and rationale, followed by task results in dependency-plan order.
The Day 18 tests cover capability-based selection, dependency ordering and
context hand-off, concurrent independent tasks within worker capacity,
invalid dependency graphs, and the explicit failure when no worker is
qualified.

## Day 19: Comparing orchestration frameworks

Day 19 compares LangGraph, the OpenAI Agents SDK, and CrewAI by implementing
the **same small workflow** in each framework. This keeps the question useful:
we compare different orchestration abstractions, rather than changing the
agent roles or task at the same time.

### Shared workflow

Each implementation receives the same topic and source notes, then performs
two logical stages:

1. A **researcher** extracts relevant facts and gaps from the supplied notes.
   The examples do not browse the web or retrieve external sources.
2. An **analyst** receives the same source notes plus the researcher's output
   and produces a cautious assessment that separates evidence from
   uncertainty.

These are two logical agent/task stages, not a promise that every framework
will make exactly two provider requests. Framework-managed agent loops may
make extra model requests; the benchmark reports the request count each
framework exposes so that overhead is visible instead of assumed away.

The comparison-only code is grouped in `src/multi_agent/comparison/`. Shared
requests, prompts, model adapter, and measurement result types are in
`common.py`; the framework implementations are:

- `langgraph.py`: a compiled graph with explicit
  `research -> analyze` nodes and shared typed state. Each node makes a direct
  OpenAI Responses API call, so the control flow and token accounting are
  visible in our code.
- `agents_sdk.py`: two `Agent`s run sequentially
  through `Runner.run`. The application explicitly passes the researcher's
  result to the analyst; the SDK supplies the agent execution loop and
  per-run usage accounting.
- `crewai.py`: two agents and two dependent tasks
  are put in a sequential `Crew`. CrewAI handles the task context hand-off and
  reports aggregated usage in its output.

This is intentionally a **code-orchestrated** Agents SDK example rather than
an LLM-selected handoff. The execution order is fixed in all three versions,
making task stages easier to compare. The work is a small
framework-comparison exercise, not yet the full decision-support platform:
there is no dynamic task allocation, Redis transport, external research tool,
or independent claim verifier in this benchmark.

### What the benchmark measures

`scripts/day19_benchmark.py` runs each implementation several times and
reports average end-to-end wall-clock latency, model request count, input
tokens, output tokens, total tokens, plus median latency. It rotates which
framework runs first on each repetition to reduce systematic ordering bias.
It also prints one answer from each implementation so you can manually
compare whether each respected the source notes and expressed uncertainty.

Token counts come from provider usage reported by the model calls. They include
the prompts sent and generated responses, so differences can reflect how each
framework formats instructions and task context. They are **not a direct
measurement of framework-internal overhead**: LangGraph does not make an
extra model call merely to orchestrate this graph, while manager-style
orchestration could. Latency includes framework work and remote API time.
Network conditions, provider load, model variability, and rate limits make a
few runs an illustrative measurement rather than a rigorous performance
claim. Use more repetitions and repeat the benchmark at different times for
stronger evidence.

#### Example observation

One illustrative run with `gpt-4o-mini` and `--runs 3` produced these results:

| Framework | Average latency (s) | Average requests | Average input tokens | Average output tokens | Average total tokens | Median latency (s) |
|---|---:|---:|---:|---:|---:|---:|
| LangGraph | 11.58 | 2.0 | 300.7 | 349.0 | 649.7 | 9.93 |
| OpenAI Agents SDK | 8.14 | 2.0 | 318.7 | 352.0 | 670.7 | 8.97 |
| CrewAI | 7.42 | 8.0 | 1676.0 | 1220.7 | 2896.7 | 7.43 |

In this particular run, CrewAI reported more model requests and token usage,
while also having the lowest measured latency. Treat that as an observation
about this run, not a general framework ranking; repeat the benchmark under
your own conditions before drawing conclusions. These numbers are example
output, not values that tests or future runs are expected to match.

The benchmark makes real, billable OpenAI calls. Set `OPENAI_API_KEY` before
running it, use a small `--runs` count first, and keep the model the same for
all three implementations. No live calls are made by the unit tests.

### Install and run

The comparison has a small, isolated environment in `day19/pyproject.toml`.
This is important because CrewAI currently requires Python below 3.14 and an
MCP SDK version that conflicts with the root project's MCP dependency. Keeping
the frameworks isolated avoids changing the environments used by the other
curriculum weeks. Run this comparison with Python 3.13:

```powershell
uv run --project 03-multi-agent-systems\day19 --python 3.13 python 03-multi-agent-systems\scripts\day19_benchmark.py --runs 3
```

Set `OPENAI_MODEL` or pass `--model` to select another model supported by your
OpenAI account. You can also change the sample topic and notes with
`--topic` and `--source-notes`. The script requires the isolated Day 19 environment and `OPENAI_API_KEY`; it
reports those requirements rather than silently skipping a framework.

The focused unit test uses a fake text model to prove that the LangGraph
research result reaches analysis and that both nodes' token usage is
aggregated. Test the whole repository with:

```powershell
uv run pytest -q
```

## Day 20: Agent-to-Agent protocol

Days 15-19 built orchestration and communication inside our application.
Day 20 moves one agent behind an HTTP service so a different process can
discover and invoke it using the A2A protocol.

```text
A2A client
    | GET /.well-known/agent-card.json
    | JSON-RPC message/send
    v
FastAPI + A2A request handler
    |
    v
ResearchNotesExecutor --> completed Task with a notes Artifact
```

### Follow one request through the service

1. **The Agent Card advertises a contract.** `create_agent_card()` describes
   the agent, its text input/output modes, the `research-notes` skill, and the
   JSON-RPC endpoint. This is discovery metadata, not proof that the agent is
   trustworthy or capable.
2. **The client discovers before calling.** The demo uses
   `A2ACardResolver` to fetch the public card, then `ClientFactory` creates a
   client from the card. The client sends an A2A message using the endpoint
   and transport the card advertises.
3. **The server handles the protocol.** `A2AFastAPIApplication` exposes the
   card route and JSON-RPC endpoint. `DefaultRequestHandler` receives the
   `message/send` request, manages the protocol-level task, and delegates
   actual work to `ResearchNotesExecutor`.
4. **The executor does the agent's work.** It reads the caller's text, marks
   the task working, adds a result Artifact, then marks the task completed.
   Empty input returns a failed task instead of a success-shaped response.
   `InMemoryTaskStore` lets the request handler track task state for this
   running process.

An A2A **Message** carries communication; a **Task** represents the unit of
work and its lifecycle; an **Artifact** carries the completed result. The SDK
handles the JSON-RPC envelope, request routing, and task bookkeeping. The
executor is still our code.

### What this demo deliberately does not do

The `ResearchNotesExecutor` is deterministic: it returns caller-supplied notes
with a label that they have not been independently verified. It does not
browse the web, call an LLM, or claim to be doing independent research. This
keeps the exercise focused on the network protocol and avoids API credentials
or usage costs.

The server binds to `127.0.0.1` and uses plain HTTP for local learning. A2A
discovery and JSON-RPC do not, by themselves, authenticate a caller or encrypt
traffic. A deployed service needs HTTPS plus an authentication and
authorization policy, and clients must treat remote Agent Cards as untrusted
input.

This lesson uses `a2a-sdk` 0.3.x and its A2A protocol 0.3 schema in an isolated
Python 3.13 environment. It does not add A2A dependencies to the root project.

### Run the service and discover it

In the first terminal, start the service from the repository root:

```powershell
uv run --project 03-multi-agent-systems\day20 --python 3.13 python 03-multi-agent-systems\scripts\day20_a2a_server.py
```

In a second terminal, discover the card and send a message:

```powershell
uv run --project 03-multi-agent-systems\day20 --python 3.13 python 03-multi-agent-systems\scripts\day20_a2a_client.py
```

The client prints the discovered skill and the returned Task, including its
status and result Artifact. Pass `--message "..."` to send different notes or
`--url http://127.0.0.1:8765` to discover a service at another base URL.

The protocol integration tests run without starting a separate server or
making external calls:

```powershell
uv run --project 03-multi-agent-systems\day20 --python 3.13 pytest -q 03-multi-agent-systems\tests\test_a2a_lesson.py
```

## Day 21: Measuring sequential and parallel agent work

Day 21 measures the execution topology, not model quality. Three simulated
workers run the same objective using controlled async delays. The benchmark
compares three ways to execute those independent tasks:

```text
Sequential baseline                 asyncio.gather
worker 1 -> worker 2 -> worker 3    worker 1 ---+
                                               +--> results
                                    worker 2 ---+
                                    worker 3 ---+

LangGraph
START -> worker 1 ---+
      -> worker 2 ---+-> aggregate -> END
      -> worker 3 ---+
```

### Why compare these three?

1. **Sequential** awaits each worker before starting the next. With delays of
   0.12, 0.20, and 0.16 seconds, its work time is approximately their sum.
2. **`asyncio.gather`** starts all three coroutines and waits for all results.
   Since these workers simulate I/O with `asyncio.sleep`, its work time is
   approximately the slowest worker's delay.
3. **LangGraph parallel branches** starts independent graph nodes from
   `START`. The aggregate node waits for all worker nodes, then combines their
   results. The graph's scheduling and state-merge work adds overhead compared
   with calling `gather` directly.

The graph stores each worker result in a list field annotated with the
`operator.add` reducer. This is the shared-state rule that lets sibling nodes
return updates to the same field without overwriting one another. The
multi-source edge to `aggregate` is a join: aggregation cannot run until every
worker branch has completed.

The benchmark runs the same workers and input through each strategy, verifies
that all strategies return identical results, rotates their order between
repetitions, and reports mean latency, median latency, and median speedup
relative to sequential execution. The LangGraph is compiled before timing, so
the graph measurements time invocations rather than graph construction.

### What the numbers mean (and don't mean)

`asyncio.gather` and LangGraph overlap **I/O waits**; they do not make
CPU-bound Python work execute simultaneously on multiple cores. This exercise
uses simulated delays to isolate scheduling behavior. Real agents can have
unequal network times, rate limits, retries, model costs, and dependencies.
Only independent tasks can safely run at the same time; a task that needs
another worker's result must wait for that dependency.

These are local timing measurements, not a universal framework ranking.
`perf_counter` measures elapsed wall-clock time, which varies with machine
load and scheduling. More repetitions make the summary less sensitive to one
noisy run, but do not replace a realistic workload benchmark. No live model or
paid API is used.

### Run the benchmark and tests

The isolated `day21/` environment supplies LangGraph and Matplotlib without
changing root dependencies. From the repository root, run:

```powershell
uv run --project 03-multi-agent-systems\day21 --python 3.13 python 03-multi-agent-systems\scripts\day21_parallel_benchmark.py --runs 5
```

To also save a median-latency chart to the repository-root
`assets/day21_latency.png`, add
`--plot`. Test the concurrency behavior with:

```powershell
uv run --project 03-multi-agent-systems\day21 --python 3.13 pytest -q 03-multi-agent-systems\tests\test_benchmarking.py
```

The chart below is a five-run sample from this environment. It plots median
latency; future runs will produce different values.

| Strategy | Mean latency (s) | Median latency (s) | Speedup vs. sequential |
|---|---:|---:|---:|
| Sequential | 0.502 | 0.501 | 1.00x |
| `asyncio.gather` | 0.204 | 0.203 | 2.47x |
| LangGraph parallel | 0.228 | 0.227 | 2.21x |

![Day 21 median-latency benchmark](../assets/day21_latency.png)
