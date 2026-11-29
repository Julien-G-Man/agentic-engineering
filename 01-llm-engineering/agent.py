import re
import json
import asyncio
from .helpers import count_tokens
from tool_calling import run_tool
from inference import BaseClient

ACTION_RE = re.compile(r"Action:\s*(\w+)\s*Action Input:\s*(\{.*\})", re.S)


async def react_loop(llm: BaseClient, tools, question, max_steps=8, budget=4000):
    tool_names = list(tools.keys()) if isinstance(tools, dict) else [t["name"] for t in tools]
    tool_desc = "\n".join(f"- {n}" for n in tool_names)
    trajectory = []
    prompt = f"Question: {question}\nAvailable tools:\n{tool_desc}\nThought:"
    tokens = count_tokens([{"role": "user", "content": prompt}])

    for step in range(max_steps):
        out = await llm.generate(prompt)
        trajectory.append({"thought": out})
        m = ACTION_RE.search(out)

        if "Final Answer:" in out:
            return out.split("Final Answer:")[-1].strip(), trajectory
        if not m or tokens > budget:
            break

        name, args = m.group(1), json.loads(m.group(2))
        if name not in tool_names:
            obs = f"Unknown tool: {name}"
        else:
            obs = run_tool(name, args)
        trajectory.append({"action": name, "obs": obs})
        prompt += f"\nObservation: {obs}\nThought:"
        tokens = count_tokens([{"role": "user", "content": prompt}])
    return "No answer", trajectory