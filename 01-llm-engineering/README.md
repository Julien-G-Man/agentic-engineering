# 01 — LLM Engineering

Week 1 deliverable: a framework-independent AI Research Agent runtime built in pure Python, without LangChain/LlamaIndex.

## What We Delivered

- Multi-provider inference (cloud + local): OpenAI, Anthropic, and Ollama via one async wrapper
- Autonomous tool selection and execution with a dynamic registry
- Stateful ReAct loop (Thought → Action → Observation → Final Answer)
- Schema-validated structured outputs with retry/repair
- Tool exception recovery and self-reflection on failure
- Streaming intermediate reasoning over SSE (FastAPI)
- Token budget tracking and loop termination guards
- State persistence (JSON) for resumable runs
- Test suite (pytest + pytest-asyncio) and CI

## Folder Structure

```
01-llm-engineering/
├── src/
│   ├── schemas.py            # Pydantic contracts (requests/responses, Provider, Person)
│   ├── helpers.py            # token counting, context trimming, repair loops
│   ├── inference.py          # async clients for Ollama/OpenAI/Anthropic + dispatch
│   ├── structured_output.py  # constrained/validated JSON generation
│   ├── tool_runtime.py       # @tool decorator, registry, safe execution
│   ├── tools.py              # concrete tools (auto-registered)
│   ├── agent.py              # Agent (planner) + AgentExecutor (runner)
│   └── main.py               # FastAPI app exposing agent over SSE
├── scripts/
│   └── run_agent.py          # local entry point
├── tests/
│   ├── conftest.py           # path setup
│   └── test_agent.py         # tool/runtime tests
├── run.py                    # run FastAPI server
└── README.md
```

## How It Works

1. `inference.py` normalizes provider calls into `InferenceRequest/Response`.
2. `tools.py` defines `@tool` functions; `tool_runtime.py` builds schemas and runs them safely.
3. `agent.py` runs the ReAct loop, streams events, persists state, and recovers from tool errors.
4. `src/main.py` exposes the agent via SSE; clients receive live thoughts/observations/final answers.

## Run

```bash
uv sync --extra dev
uv run python 01-llm-engineering/run.py
```

Optional: set `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`; run Ollama locally for local inference.
