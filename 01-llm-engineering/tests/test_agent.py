import pytest
from unittest.mock import AsyncMock

import src.tools  # noqa: F401
from src.tool_runtime import run_tool, registry
from src.agent import Agent, AgentExecutor, AgentConfig


@pytest.mark.asyncio
async def test_tool_invocation_correctness():
    result = run_tool("calculator", {"expression": "2 + 3"})
    assert result == "5"


@pytest.mark.asyncio
async def test_message_history_integrity():
    mock_llm = AsyncMock()
    mock_llm.generate.return_value.text = "Final Answer: done"
    agent = AgentExecutor(Agent(llm=mock_llm, tools=registry, config=AgentConfig(max_steps=2)))
    answer = await agent.run("hi")
    assert answer == "done"
    assert len(agent.trajectory) >= 1


@pytest.mark.asyncio
async def test_runtime_boundary_limits():
    mock_llm = AsyncMock()
    mock_llm.generate.return_value.text = "Thought: loop"
    agent = AgentExecutor(Agent(llm=mock_llm, tools=registry, config=AgentConfig(max_steps=2, budget=1)))
    answer = await agent.run("hi")
    assert answer == "No answer"
    assert mock_llm.generate.await_count <= 2
