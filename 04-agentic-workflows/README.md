# Week 4 - Advanced Agentic Workflows

This week builds one system: **Suture**, an agent that takes an error report
and a failing test and produces a tested fix. Each day adds a capability to it.
The code lives in `src/suture/`.

## Day 22: Plan-and-execute with reflection

### The graph

```text
START -> reproduce -> plan -> write -> test -> finish -> END
                       ^       ^        |
                       |       |      failed
                       |       |        v
                       |       +---- reflect
                       +-- same error --+
```

1. **reproduce** runs the original code. If the tests already pass there is no
   bug to fix, so it stops before spending any model calls.
2. **plan** asks the model for a diagnosis and an approach, but no code.
3. **write** asks for the complete corrected module.
4. **test** runs that code in a Docker sandbox. This decides pass or fail; the
   model has no say in it.
5. **reflect** asks why the attempt failed and what to change. The lesson is
   added to the state, and every later attempt reads it.

After a failure, three plain functions in `graph.py` choose what happens next:

| Situation | Next step | Why |
|---|---|---|
| Attempt limit reached | finish | A loop needs a guaranteed end |
| Test disputed, after two or more attempts | finish | The test may be wrong |
| Same failure twice in a row | plan | The approach is wrong, not just the code |
| A different failure | write | Something changed, so keep the plan |

### The state is the agent's memory

`FixState` holds two kinds of field. `draft` is *replaced* by each new value.
`plans`, `attempts` and `reflections` are *appended to*, using the same
`operator.add` reducer as Day 16. The routing depends on that history: "same
failure twice" can only be answered if the previous attempt was kept.

### Running code we do not trust

Each attempt gets a new container with no network, no root user, a read-only
system, and limits on memory, processes and time. `sandbox/runner.py` runs
pytest in a child process so that it can still report a hang or crash.

The sandbox separates two kinds of failure:

- **The code failed** (wrong answer, timeout, out of memory). This is a
  `TestRun`, and the agent can learn from it.
- **The sandbox failed** (Docker is down, image missing). This raises
  `SandboxError`, because reflecting on it would teach the agent a false lesson.
  Recovering from these is Day 24's job.

### Trusting a pass

- The agent never returns tests, only the module, so it cannot weaken them.
- Exit code 0 is not enough. Every visible test must also be reported as
  passed, which catches code that exits early.
- Each bug has `hidden_tests.py`, which the agent never sees. They run after the
  graph finishes and catch fixes that only fit the visible examples.

### What happened on the first real runs

Both used `qwen3.5:4b` on a CPU, on the `split_bill` bug.

1. **Three attempts, no fix.** The model returned a filename instead of code.
   Its reflections described the problem correctly, but could not solve it: the
   output field was named `source`, and Ollama does not show schema descriptions
   to the model. The field is now `python_code`, and `describe_fields` puts the
   descriptions in the prompt.
2. **Fixed on the first attempt, but the hidden tests failed.** The report says
   fewer than one person must be rejected. The visible test only checks zero,
   and so did the fix, so `-2` was still accepted.

Reflection can correct the model's mistakes, but not an unclear prompt or a gap
in the tests.

### Limitations

- The candidate code and pytest share a process, so deliberately hostile code
  could still fake a passing report.
- Docker shares the host's kernel. Use stronger isolation, such as gVisor or a
  microVM, for hostile code in production.
- An incident is one module, not a whole repository.

### Run it

Docker and Ollama must be running. From the repository root:

```powershell
docker build -t suture-sandbox:latest 04-agentic-workflows\sandbox
uv run python 04-agentic-workflows\scripts\day22_fix_bug.py split_bill
uv run pytest 04-agentic-workflows\tests
```

The graph tests need neither Docker nor a model. The container tests are skipped
if the sandbox image has not been built.
