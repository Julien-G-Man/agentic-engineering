import asyncio
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .helpers import count_tokens
from .inference import BaseClient, InferenceRequest, clients
from .tool_runtime import run_tool

SYSTEM_PROMPT = "You are a research agent. Use tools when needed. End with a clear Final Answer."

ACTION_RE = re.compile(r"Action:\s*(\w+)\s*Action Input:\s*(\{.*\})", re.S)
logger = logging.getLogger("agent")


@dataclass
class AgentConfig:
    provider: str = "ollama"
    model: str = "llama3.2"
    max_steps: int = 8
    budget: int = 4000
    state_path: str | None = None
    use_tools: bool = False


class Agent:
    """Planner: decides next thought/action given a prompt."""

    def __init__(self, llm: BaseClient = None, tools=None, config: AgentConfig | None = None):
        self.llm = llm
        self.tools = tools or {}
        self.config = config or AgentConfig()
        if self.llm is None:
            self.llm = clients[self.config.provider]

    def tool_names(self):
        if isinstance(self.tools, dict):
            return list(self.tools.keys())
        return [t.get("name") for t in self.tools]

    def tool_schemas(self):
        if isinstance(self.tools, dict):
            return [v[2] for v in self.tools.values()]
        return self.tools

    async def plan(self, prompt, use_tools=False):
        system = SYSTEM_PROMPT
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        req = InferenceRequest(
            provider=self.config.provider,
            model=self.config.model,
            messages=messages,
            max_tokens=512,
        )
        if use_tools or self.config.use_tools:
            resp = await self.llm.generate(req, tools=self.tool_schemas())
            return resp.text, resp.tool_calls
        resp = await self.llm.generate(req)
        return resp.text, []
    

class AgentExecutor:
    """Runner: executes the ReAct loop using an Agent."""

    def __init__(self, agent: Agent):
        self.agent = agent
        self.trajectory: list[dict[str, Any]] = []
        self._load_state()

    def _load_state(self):
        if self.agent.config.state_path and Path(self.agent.config.state_path).exists():
            self.trajectory = json.loads(Path(self.agent.config.state_path).read_text())

    def _save_state(self):
        if self.agent.config.state_path:
            Path(self.agent.config.state_path).write_text(json.dumps(self.trajectory, indent=2))

    async def _run_tool_safe(self, name, args, timeout=10):
        try:
            return await asyncio.wait_for(asyncio.to_thread(run_tool, name, args), timeout)
        except Exception as e:
            return {"error": str(e), "tool": name}

    async def stream(self, question, use_tools=None):
        use_tools = self.agent.config.use_tools if use_tools is None else use_tools
        tool_names = self.agent.tool_names()
        tool_desc = "\n".join(f"- {name}" for name in tool_names)
        prompt = f"Question: {question}\nAvailable tools:\n{tool_desc}\nThought:"
        tokens = count_tokens([{"role": "user", "content": prompt}])

        yield {"type": "log", "content": f"query={question} model={self.agent.config.model} provider={self.agent.config.provider} tools={tool_names}"}
        logger.info("query=%s model=%s provider=%s tools=%s", question, self.agent.config.model, self.agent.config.provider, tool_names)

        for _ in range(self.agent.config.max_steps):
            out, tool_calls = await self.agent.plan(prompt, use_tools=use_tools)
            yield {"type": "thought", "content": out}
            self.trajectory.append({"thought": out})

            if tool_calls:
                for tc in tool_calls:
                    name = tc.get("name")
                    try:
                        args = json.loads(tc.get("arguments", "{}"))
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
                continue

            if "Final Answer:" in out:
                answer = out.split("Final Answer:")[-1].strip()
                self._save_state()
                yield {"type": "final", "content": answer}
                return

            match = ACTION_RE.search(out)
            if tokens > self.agent.config.budget:
                break
            if not match:
                self._save_state()
                yield {"type": "final", "content": out.strip()}
                return

            name, raw_args = match.group(1), match.group(2)
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {}

            yield {"type": "log", "content": f"action={name} args={args}"}
            logger.info("action=%s args=%s", name, args)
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

    async def run(self, question, use_tools=None):
        answer = "No answer"
        async for event in self.stream(question, use_tools=use_tools):
            if event["type"] == "final":
                answer = event["content"]
        return answer


def get_agent(provider="ollama", model="llama3.2", use_tools=False):
    try:
        from . import tools as _tools  # noqa: F401
    except ImportError:
        from . import tools  # noqa: F401
    from .tool_runtime import registry

    agent_tools = registry if use_tools else None
    agent = Agent(llm=None, tools=agent_tools, config=AgentConfig(provider=provider, model=model, use_tools=use_tools))
    return AgentExecutor(agent)


# Backward-compatible wrappers
async def react_stream(question, provider="ollama", model="llama3.2", tools=None, llm=None, max_steps=8, budget=4000, state_path=None):
    agent = Agent(llm=llm, tools=tools, config=AgentConfig(provider=provider, model=model, max_steps=max_steps, budget=budget, state_path=state_path))
    executor = AgentExecutor(agent)
    async for event in executor.stream(question):
        yield event


async def react_loop(question, provider="ollama", model="llama3.2", tools=None, llm=None, max_steps=8, budget=4000, state_path=None):
    agent = Agent(llm=llm, tools=tools, config=AgentConfig(provider=provider, model=model, max_steps=max_steps, budget=budget, state_path=state_path))
    executor = AgentExecutor(agent)
    return await executor.run(question)
