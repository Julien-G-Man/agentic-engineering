import operator
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Annotated, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from multi_agent.models.allocation import (
    PlannedTask, AllocationRequest, TaskPlan, 
    WorkerProfile, TaskResult, TaskAssignment, 
    AllocationResponse
)

WorkerExecutor = Callable[[TaskAssignment], Awaitable[str]]


class TaskPlanner(Protocol):
    async def decompose(
        self,
        objective: str,
        workers: Sequence[WorkerProfile],
    ) -> TaskPlan:
        """Break an objective into a dependency-aware plan."""
        ...


@dataclass(frozen=True)
class WorkerRegistration:
    profile: WorkerProfile
    execute: WorkerExecutor


class AllocationState(TypedDict, total=False):
    objective: str
    plan: TaskPlan
    current_assignments: list[TaskAssignment]
    assignments: Annotated[list[TaskAssignment], operator.add]
    results: Annotated[list[TaskResult], operator.add]
    answer: str


class WorkerState(TypedDict):
    assignment: TaskAssignment


class PlannerWorkerSystem:
    def __init__(
        self,
        planner: TaskPlanner,
        workers: Sequence[WorkerRegistration],
    ) -> None:
        if not workers:
            raise ValueError("At least one worker must be configured")
        worker_ids = [worker.profile.worker_id for worker in workers]
        if len(worker_ids) != len(set(worker_ids)):
            raise ValueError("Worker IDs must be unique")

        self._planner = planner
        self._workers = {
            worker.profile.worker_id: worker for worker in workers
        }
        self._graph = self._build_graph().compile()

    def _build_graph(self) -> StateGraph:
        graph = StateGraph(AllocationState)

        async def plan(state: AllocationState) -> dict[str, TaskPlan]:
            worker_profiles = [
                registration.profile
                for registration in self._workers.values()
            ]
            task_plan = await self._planner.decompose(
                objective=state["objective"],
                workers=worker_profiles,
            )
            validated_plan = TaskPlan.model_validate(task_plan)
            self._validate_worker_coverage(validated_plan)
            return {"plan": validated_plan}

        def allocate(
            state: AllocationState,
        ) -> dict[str, list[TaskAssignment]]:
            completed = {result.task_id for result in state["results"]}
            results_by_task = {
                result.task_id: result for result in state["results"]
            }
            tasks_by_id = {task.task_id: task for task in state["plan"].tasks}
            ready_tasks = [
                task
                for task in state["plan"].tasks
                if task.task_id not in completed
                and set(task.dependencies).issubset(completed)
            ]
            ready_tasks.sort(key=lambda task: (-task.priority, task.task_id))

            assigned_load = {worker_id: 0 for worker_id in self._workers}
            assignments = []
            for task in ready_tasks:
                bids = self._collect_bids(task, assigned_load)
                if not bids:
                    if assignments:
                        break
                    raise RuntimeError(
                        f"No available worker can accept task '{task.task_id}'"
                    )
                worker_id, score, rationale = bids[0]
                assigned_load[worker_id] += 1
                assignments.append(
                    TaskAssignment(
                        task=task,
                        worker_id=worker_id,
                        bid_score=score,
                        bid_rationale=rationale,
                        dependency_results=[
                            results_by_task[dependency]
                            for dependency in task.dependencies
                        ],
                    )
                )

            if not assignments and len(completed) != len(tasks_by_id):
                raise RuntimeError(
                    "No tasks are ready, but the plan is not complete"
                )
            return {
                "current_assignments": assignments,
                "assignments": assignments,
            }

        def dispatch(
            state: AllocationState,
        ) -> list[Send] | str:
            if len(state["results"]) == len(state["plan"].tasks):
                return "finalize"
            return [
                Send(
                    assignment.worker_id,
                    {"assignment": assignment},
                )
                for assignment in state["current_assignments"]
            ]

        def make_worker_node(registration: WorkerRegistration):
            async def execute(state: WorkerState) -> dict[str, list[TaskResult]]:
                assignment = state["assignment"]
                result = await registration.execute(assignment)
                task_result = TaskResult(
                    task_id=assignment.task.task_id,
                    worker_id=registration.profile.worker_id,
                    result=result,
                )
                return {"results": [task_result]}

            return execute

        def finalize(state: AllocationState) -> dict[str, str]:
            results_by_task = {
                result.task_id: result for result in state["results"]
            }
            ordered_results = [
                results_by_task[task.task_id] for task in state["plan"].tasks
            ]
            answer = "\n".join(
                f"{result.task_id} ({result.worker_id}): {result.result}"
                for result in ordered_results
            )
            return {"answer": answer}

        graph.add_node("plan", plan)
        graph.add_node("allocate", allocate)
        graph.add_node("finalize", finalize)
        for registration in self._workers.values():
            worker_id = registration.profile.worker_id
            graph.add_node(worker_id, make_worker_node(registration))
            graph.add_edge(worker_id, "allocate")

        graph.add_edge(START, "plan")
        graph.add_edge("plan", "allocate")
        graph.add_conditional_edges("allocate", dispatch)
        graph.add_edge("finalize", END)
        return graph

    def _validate_worker_coverage(self, plan: TaskPlan) -> None:
        for task in plan.tasks:
            if not any(
                set(task.required_capabilities).issubset(
                    registration.profile.capabilities
                )
                for registration in self._workers.values()
            ):
                required = ", ".join(task.required_capabilities)
                raise ValueError(
                    f"No worker has all required capabilities for task "
                    f"'{task.task_id}': {required}"
                )

    def _collect_bids(
        self,
        task: PlannedTask,
        assigned_load: dict[str, int],
    ) -> list[tuple[str, float, str]]:
        bids = []
        for worker_id, registration in self._workers.items():
            profile = registration.profile
            load = assigned_load[worker_id]
            if load >= profile.max_concurrency:
                continue
            if not set(task.required_capabilities).issubset(profile.capabilities):
                continue

            skill_levels = [
                profile.capabilities[capability]
                for capability in task.required_capabilities
            ]
            skill_score = mean(skill_levels)
            load_penalty = load / profile.max_concurrency * 0.25
            score = skill_score - load_penalty
            rationale = (
                f"mean skill {skill_score:.2f} minus utilization penalty "
                f"{load_penalty:.2f}"
            )
            bids.append((worker_id, score, rationale))
        return sorted(bids, key=lambda bid: (-bid[1], bid[0]))

    async def run(self, request: AllocationRequest) -> AllocationResponse:
        result = await self._graph.ainvoke(
            {
                "objective": request.objective,
                "assignments": [],
                "results": [],
            }
        )
        return AllocationResponse(
            objective=request.objective,
            plan=result["plan"],
            assignments=result["assignments"],
            results=result["results"],
            answer=result["answer"],
        )
