# Week 4 - Advanced Agentic Workflows

This week builds one system: **Suture**, an agent that takes an error report
and a failing test and produces a tested fix, which a human must approve. Each
day adds a capability. The code lives in `src/suture/`.

```text
reproduce -> plan -> write -> test --passed--> ask_human --approve--> apply
              ^       ^        |                 |     |
              |       |      failed              |     +--reject--> finish
              |       |        v                 |
              |       +---- reflect              +--hint--> write
              +-- same error --+
```

## Day 22: Plan-and-execute with reflection

- **Reproduce first.** If the tests already pass there is no bug to fix, so no
  model call is made.
- **Pytest decides, not the model.** Code runs in a Docker sandbox with no
  network, no root user and strict limits. The agent never edits the tests.
- **Failures become lessons.** `reflect` records why an attempt failed, and
  later attempts see whether each lesson helped. A new error keeps the plan; the
  same error twice triggers a new plan. Work continues from the best attempt.
- **Tests can be wrong.** The agent may dispute a test, but only by quoting the
  error report, and Python checks the quote.
- **Hidden tests** catch fixes that only fit the visible examples. The agent
  never sees them.

The first real runs showed the limits: reflection cannot repair an unclear
prompt, a gap in the tests, or a model that is too weak for the bug.

## Day 23: Human approval and durable state

Suture asks a human when a fix is ready, a test is disputed, or it runs out of
attempts. The human can approve, reject, or send a hint, which earns two more
attempts.

- **State is saved after every step** in SQLite (`store.py`). A paused review
  survives a restart because nothing needs to be running while it waits.
- **Asking and acting are separate steps.** A resumed step runs again from its
  first line, so `ask_human` changes nothing. `apply` writes the fix, and running
  it twice gives the same file. The original source is never overwritten.
- **An approval names the exact code** by its hash, so it cannot apply to a
  version the reviewer never saw.
- **One answer counts.** The API (`api.py`) locks each incident, and a clashing
  answer gets `409`. The reviewer's name comes from their token, not the request.

| Request | Purpose |
|---|---|
| `POST /incidents` | Start a run in the background |
| `GET /incidents/{id}` | See its state, review or result |
| `GET /reviews` | List what is waiting for a human |
| `POST /reviews/{id}/decision` | Approve, reject or hint |

## Limitations

- If the server dies while the agent is working, the progress is saved but
  nothing restarts the run. Day 24 (Temporal) addresses this.
- The lock works within one server process only.
- Tests that cannot run at all are treated as a confirmed bug.
- Candidate code shares a process with pytest, and Docker shares the host's
  kernel, so this is not safe for deliberately hostile code.
- An incident is one module, not a whole repository.

## Run it

Docker must be running. From the repository root:

```powershell
docker build -t suture-sandbox:latest 04-agentic-workflows\sandbox
uv run pytest 04-agentic-workflows\tests
uv run python 04-agentic-workflows\scripts\day22_fix_bug.py split_bill  # needs Ollama
uv run python 04-agentic-workflows\scripts\day23_server.py
```

The server needs `SUTURE_REVIEWERS=name:token` in `.env`, with tokens of at least
32 characters. Open http://127.0.0.1:8023/docs to use it. By default it uses a
canned fix for `split_bill`; pass `--model qwen3.5:4b` for a real model.
