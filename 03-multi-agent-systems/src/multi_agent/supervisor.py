import operator
from collections.abc import Awaitable, Callable, Sequence
from typing import Annotated, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from multi_agent.models.agent import (
    AgentAssignment,
    AgentFinding,
    DecisionSupportRequest,
    DecisionSupportResponse,
    SupervisorPlan,
)


class SupervisorRouter(Protocol):
    async def route(
        self,
        question: str,
        available_agents: Sequence[str],
    ) -> SupervisorPlan:
        """Select and describe the specialist tasks for a request."""
        ...


class AgentTask(TypedDict):
    question: str
    assignment: AgentAssignment


AgentWorker = Callable[[AgentTask], Awaitable[str]]


class SupervisorState(TypedDict, total=False):
    question: str
    plan: SupervisorPlan
    findings: Annotated[list[AgentFinding], operator.add]
    answer: str


class WorkerState(TypedDict):
    question: str
    assignment: AgentAssignment


class DecisionSupportSystem:
    def __init__(
        self,
        router: SupervisorRouter,
        agents: dict[str, AgentWorker],
    ) -> None:
        if not agents:
            raise ValueError("At least one specialist agent must be configured")
        self._agents = dict(agents)
        self._graph = self._build_graph(router).compile()

    def _build_graph(self, router: SupervisorRouter) -> StateGraph:
        graph = StateGraph(SupervisorState)

        async def supervise(state: SupervisorState) -> dict[str, SupervisorPlan]:
            plan = await router.route(
                question=state["question"],
                available_agents=tuple(self._agents),
            )
            unknown_agents = {
                assignment.agent for assignment in plan.assignments
            } - self._agents.keys()
            if unknown_agents:
                raise ValueError(
                    "Supervisor selected unconfigured agents: "
                    + ", ".join(sorted(unknown_agents))
                )
            return {"plan": plan}

        def dispatch(state: SupervisorState) -> list[Send]:
            return [
                Send(
                    assignment.agent,
                    {
                        "question": state["question"],
                        "assignment": assignment,
                    },
                )
                for assignment in state["plan"].assignments
            ]

        def make_worker(agent_name: str, worker: AgentWorker):
            async def run_agent(state: WorkerState) -> dict[str, list[AgentFinding]]:
                assignment = state["assignment"]
                result = await worker(
                    {
                        "question": state["question"],
                        "assignment": assignment,
                    }
                )
                finding = AgentFinding(
                    agent=agent_name,
                    task=assignment.task,
                    finding=result,
                )
                return {"findings": [finding]}

            return run_agent

        def aggregate(state: SupervisorState) -> dict[str, str]:
            answer = "\n".join(
                f"{finding.agent}: {finding.finding}"
                for finding in state["findings"]
            )
            return {"answer": answer}

        graph.add_node("supervisor", supervise)
        graph.add_node("aggregate", aggregate)
        for agent_name, worker in self._agents.items():
            graph.add_node(agent_name, make_worker(agent_name, worker))

        graph.add_edge(START, "supervisor")
        graph.add_conditional_edges("supervisor", dispatch)
        for agent_name in self._agents:
            graph.add_edge(agent_name, "aggregate")
        graph.add_edge("aggregate", END)
        return graph

    async def answer(self, request: DecisionSupportRequest) -> DecisionSupportResponse:
        result = await self._graph.ainvoke({"question": request.question})
        return DecisionSupportResponse(
            question=request.question,
            plan=result["plan"],
            findings=result["findings"],
            answer=result["answer"],
        )
