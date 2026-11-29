import re
import json
import asyncio
from pathlib import Path
from .helpers import count_tokens
from .inference import InferenceRequest, BaseClient, OpenAIClient, clients
from .tool_calling import registry, run_tool_safe, run_tool

ACTION_RE = re.compile(r"Action:\s*(\w+)\s*Action Input:\s*(\{.*\})", re.S)


def load_state(path):
    if path and Path(path).exists():
        return json.loads(Path(path).read_text())
    return []


def save_state(path, trajectory):
    if path:
        Path(path).write_text(json.dumps(trajectory, indent=2))


async def react_stream(question, provider="ollama", model="llama3.2", tools=None, llm=None, max_steps=8, budget=4000, state_path=None):
    tools = tools or {}
    llm: BaseClient = llm or clients[provider]
    tool_names = list(tools.keys()) if isinstance(tools, dict) else [t.get("name") for t in tools]
    tool_desc = "\n".join(f"- {name}" for name in tool_names)
    trajectory = load_state(state_path)
    prompt = f"Question: {question}\nAvailable tools:\n{tool_desc}\nThought:"
    tokens = count_tokens([{"role": "user", "content": prompt}])

    for step in range(max_steps):
        req = InferenceRequest(provider=provider, model=model, messages=[{"role": "user", "content": prompt}], max_tokens=512)
        resp = await llm.generate(req)
        out = resp.text
        yield {"type": "thought", "content": out}
        trajectory.append({"thought": out})

        if "Final Answer:" in out:
            answer = out.split("Final Answer:")[-1].strip()
            save_state(state_path, trajectory)
            yield {"type": "final", "content": answer}
            return

        match = ACTION_RE.search(out)
        if not match or tokens > budget:
            break

        name, raw_args = match.group(1), match.group(2)
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            args = {}

        if name not in tool_names:
            obs = {"error": f"Unknown tool: {name}"}
        else:
            obs = await run_tool_safe(name, args)
        yield {"type": "observation", "tool": name, "content": obs}
        trajectory.append({"action": name, "args": args, "observation": obs})
        prompt += f"\nObservation: {obs}\nThought:"
        tokens = count_tokens([{"role": "user", "content": prompt}])

    save_state(state_path, trajectory)
    yield {"type": "final", "content": "No answer"}


async def react_loop(question, provider="ollama", model="llama3.2", tools=None, llm=None, max_steps=8, budget=4000, state_path=None):
    answer = "No answer"
    async for event in react_stream(question, provider, model, tools, llm, max_steps, budget, state_path):
        if event["type"] == "final":
            answer = event["content"]
    return answer


_openai: OpenAIClient = clients["openai"]

async def agent_run(req, tools):
    messages = list(req.messages)
    while True:
        text, tool_calls, *_ = await _openai.generate_with_tools(req, tools=tools)
        if not tool_calls:
            return text
        for tc in tool_calls:
            result = run_tool(tc["name"], json.loads(tc["arguments"]))
            messages.append({"role": "tool", "tool_call_id": tc["call_id"], "content": str(result)})
        req.messages = messages