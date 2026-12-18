import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from multi_agent.models import (
    AgentAssignment,
    DecisionSupportRequest,
    SupervisorPlan,
)  # noqa: E402
from multi_agent.supervisor import AgentTask, DecisionSupportSystem  # noqa: E402


class DemoRouter:
    async def route(
        self,
        question: str,
        available_agents: tuple[str, ...],
    ) -> SupervisorPlan:
        del available_agents
        assignments = [
            AgentAssignment(agent="researcher", task=f"Find relevant context for: {question}"),
            AgentAssignment(agent="analyst", task=f"Identify implications of: {question}"),
        ]
        return SupervisorPlan(assignments=assignments)


async def research(task: AgentTask) -> str:
    return f"Research summary for '{task['question']}'"


async def analyze(task: AgentTask) -> str:
    return f"Key considerations for '{task['question']}'"


async def main() -> None:
    system = DecisionSupportSystem(
        router=DemoRouter(),
        agents={"researcher": research, "analyst": analyze},
    )
    response = await system.answer(
        DecisionSupportRequest(question="Should we adopt a multi-agent workflow?")
    )
    print(response.answer)


if __name__ == "__main__":
    asyncio.run(main())
