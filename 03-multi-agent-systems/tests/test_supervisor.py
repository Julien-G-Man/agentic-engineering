import asyncio

import pytest
from src.multi_agent.models import (
    AgentAssignment,
    DecisionSupportRequest,
    SupervisorPlan,
)
from src.multi_agent.supervisor import AgentTask, DecisionSupportSystem


class FixedRouter:
    def __init__(self, plan: SupervisorPlan) -> None:
        self.plan = plan
        self.available_agents: tuple[str, ...] = ()

    async def route(
        self,
        question: str,
        available_agents: tuple[str, ...],
    ) -> SupervisorPlan:
        assert question == "Evaluate the proposal"
        self.available_agents = available_agents
        return self.plan


def assignment(agent: str, task: str) -> AgentAssignment:
    return AgentAssignment(agent=agent, task=task)


@pytest.mark.asyncio
async def test_supervisor_fans_out_and_aggregates_specialist_findings():
    completed: list[str] = []

    async def specialist(task: AgentTask) -> str:
        await asyncio.sleep(0)
        completed.append(task["assignment"].agent)
        return f"Result from {task['assignment'].agent}"

    router = FixedRouter(
        SupervisorPlan(
            assignments=[
                assignment("researcher", "Gather evidence"),
                assignment("analyst", "Assess impact"),
            ]
        )
    )
    system = DecisionSupportSystem(
        router=router,
        agents={"researcher": specialist, "analyst": specialist},
    )

    response = await system.answer(
        DecisionSupportRequest(question="Evaluate the proposal")
    )

    assert set(completed) == {"researcher", "analyst"}
    assert set(router.available_agents) == {"researcher", "analyst"}
    assert {finding.agent for finding in response.findings} == {
        "researcher",
        "analyst",
    }
    assert "Result from researcher" in response.answer
    assert "Result from analyst" in response.answer


@pytest.mark.asyncio
async def test_supervisor_rejects_assignments_to_unconfigured_agents():
    router = FixedRouter(
        SupervisorPlan(assignments=[assignment("unknown", "Do the task")])
    )
    system = DecisionSupportSystem(router=router, agents={"researcher": _worker})

    with pytest.raises(ValueError, match="unconfigured agents: unknown"):
        await system.answer(DecisionSupportRequest(question="Evaluate the proposal"))


async def _worker(task: AgentTask) -> str:
    return task["assignment"].task


def test_plan_rejects_duplicate_agent_assignments():
    with pytest.raises(ValueError, match="only be assigned once"):
        SupervisorPlan(
            assignments=[
                assignment("researcher", "Task one"),
                assignment("researcher", "Task two"),
            ]
        )


def test_request_rejects_whitespace_only_question():
    with pytest.raises(ValueError, match="Question must not be empty"):
        DecisionSupportRequest(question="  ")
