import re
import json
import asyncio
from typing import Any
from pathlib import Path
from functools import lru_cache
from dataclasses import dataclass
from helpers import count_tokens
from tool_runtime import run_tool, registry
from inference import BaseClient, InferenceRequest, clients

ACTION_RE = re.compile(r"Action:\s*(\w+)\s*Action Input:\s*(\{.*\})", re.S)


@dataclass
class AgentConfig:
    provider: str = "ollama"
    model: str = "llama3.2"
    max_steps: int = 8
    budget: int = 4000
    state_path: str | None = None


class Agent:
    def __init__(self, llm: type[BaseClient] = None, tools=None, config: AgentConfig | None = None):
        self.llm = llm
        self.tools = tools or {}
        self.config = config or AgentConfig()
        if self.llm is None:
            self.llm = clients[self.config.provider]
        self.trajectory: list[dict[str, Any]] = []
        self._load_state()

    def _tool_names(self):
        if isinstance(self.tools, dict):
            return list(self.tools.keys())
        return [t.get("name") for t in self.tools]

    def _load_state(self):
        if self.config.state_path and Path(self.config.state_path).exists():
            self.trajectory = json.loads(Path(self.config.state_path).read_text())

    def _save_state(self):
        if self.config.state_path:
            Path(self.config.state_path).write_text(json.dumps(self.trajectory, indent=2))

    async def _run_tool_safe(self, name, args, timeout=10):
        try:
            return await asyncio.wait_for(asyncio.to_thread(run_tool, name, args), timeout)
        except Exception as e:
            return {"error": str(e), "tool": name}

    async def stream(self, question):
        tool_names = self._tool_names()
        tool_desc = "\n".join(f"- {name}" for name in tool_names)
        prompt = f"Question: {question}\nAvailable tools:\n{tool_desc}\nThought:"
        tokens = count_tokens([{"role": "user", "content": prompt}])

        for _ in range(self.config.max_steps):
            req = InferenceRequest(
                provider=self.config.provider,
                model=self.config.model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=512,
            )
            resp = await self.llm.generate(req)
            out = resp.text
            yield {"type": "thought", "content": out}
            self.trajectory.append({"thought": out})

            if "Final Answer:" in out:
                answer = out.split("Final Answer:")[-1].strip()
                self._save_state()
                yield {"type": "final", "content": answer}
                return

            match = ACTION_RE.search(out)
            if not match or tokens > self.config.budget:
                break

            name, raw_args = match.group(1), match.group(2)
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {}

            if name not in tool_names:
                obs = {"error": f"Unknown tool: {name}"}
            else:
                obs = await self._run_tool_safe(name, args)
            yield {"type": "observation", "tool": name, "content": obs}
            self.trajectory.append({"action": name, "args": args, "observation": obs})
            prompt += f"\nObservation: {obs}\nThought:"
            tokens = count_tokens([{"role": "user", "content": prompt}])

        self._save_state()
        yield {"type": "final", "content": "No answer"}

    async def run(self, question):
        answer = "No answer"
        async for event in self.stream(question):
            if event["type"] == "final":
                answer = event["content"]
        return answer


@lru_cache(maxsize=None)
def get_agent(provider: str = "ollama", model: str = "llama3.2", tools=None):
    from inference import clients
    from tool_runtime import registry

    tools = tools if tools is not None else registry
    return Agent(llm=clients[provider], tools=tools, config=AgentConfig(provider=provider, model=model))


async def react_stream(question, provider="ollama", model="llama3.2", tools=None, llm=None, max_steps=8, budget=4000, state_path=None):
    agent = Agent(llm=llm, tools=tools, config=AgentConfig(provider=provider, model=model, max_steps=max_steps, budget=budget, state_path=state_path))
    async for event in agent.stream(question):
        yield event


async def react_loop(question, provider="ollama", model="llama3.2", tools=None, llm=None, max_steps=8, budget=4000, state_path=None):
    agent = Agent(llm=llm, tools=tools, config=AgentConfig(provider=provider, model=model, max_steps=max_steps, budget=budget, state_path=state_path))
    return await agent.run(question)

try:
    from . import tools  # noqa: F401
except ImportError:
    import tools  # noqa: F401

