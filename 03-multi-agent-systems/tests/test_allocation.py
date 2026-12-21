import asyncio

import pytest
from multi_agent.models.allocation import (
    AllocationRequest,
    PlannedTask,
    TaskAssignment,
    TaskPlan,
    WorkerProfile,
)
from multi_agent.allocation import (
    PlannerWorkerSystem, 
    WorkerRegistration
)


class FixedPlanner:
    def __init__(self, plan: TaskPlan) -> None:
        self.plan = plan
        self.workers_seen: list[WorkerProfile] = []

    async def decompose(self, objective, workers):
        assert objective == "Evaluate the proposal"
        self.workers_seen = list(workers)
        return self.plan


def task(
    task_id: str,
    capability: str,
    *,
    dependencies: list[str] | None = None,
    priority: int = 3,
) -> PlannedTask:
    return PlannedTask(
        task_id=task_id,
        description=f"Complete {task_id}",
        required_capabilities=[capability],
        dependencies=dependencies or [],
        priority=priority,
    )


def worker(
    worker_id: str,
    capabilities: dict[str, int],
    execute,
    *,
    max_concurrency: int = 1,
) -> WorkerRegistration:
    return WorkerRegistration(
        profile=WorkerProfile(
            worker_id=worker_id,
            capabilities=capabilities,
            max_concurrency=max_concurrency,
        ),
        execute=execute,
    )


@pytest.mark.asyncio
async def test_planner_decomposes_and_capability_bids_choose_the_best_worker():
    async def should_not_run(assignment: TaskAssignment) -> str:
        return assignment.task.task_id

    async def expert(assignment: TaskAssignment) -> str:
        return f"Handled {assignment.task.task_id}"

    planner = FixedPlanner(
        TaskPlan(tasks=[task("research", "research")])
    )
    system = PlannerWorkerSystem(
        planner,
        [
            worker("generalist", {"research": 2}, should_not_run),
            worker("researcher", {"research": 5}, expert),
        ],
    )

    response = await system.run(
        AllocationRequest(objective="Evaluate the proposal")
    )

    assert {profile.worker_id for profile in planner.workers_seen} == {
        "generalist",
        "researcher",
    }
    assert response.assignments[0].worker_id == "researcher"
    assert response.assignments[0].bid_score == 5
    assert response.results[0].result == "Handled research"


@pytest.mark.asyncio
async def test_dependent_task_waits_and_receives_prerequisite_result():
    execution_order: list[str] = []
    received_dependency: list[str] = []

    async def execute(assignment: TaskAssignment) -> str:
        task_id = assignment.task.task_id
        execution_order.append(task_id)
        if task_id == "analyze":
            received_dependency.extend(
                result.result for result in assignment.dependency_results
            )
        await asyncio.sleep(0)
        return f"Result for {task_id}"

    planner = FixedPlanner(
        TaskPlan(
            tasks=[
                task("research", "research"),
                task("analyze", "analysis", dependencies=["research"]),
            ]
        )
    )
    system = PlannerWorkerSystem(
        planner,
        [
            worker(
                "specialist",
                {"research": 5, "analysis": 5},
                execute,
            )
        ],
    )

    response = await system.run(
        AllocationRequest(objective="Evaluate the proposal")
    )

    assert execution_order == ["research", "analyze"]
    assert received_dependency == ["Result for research"]
    assert [item.task.task_id for item in response.assignments] == [
        "research",
        "analyze",
    ]


@pytest.mark.asyncio
async def test_independent_tasks_run_concurrently_within_worker_capacity():
    active = 0
    max_active = 0

    async def execute(assignment: TaskAssignment) -> str:
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        await asyncio.sleep(0.02)
        active -= 1
        return assignment.task.task_id

    planner = FixedPlanner(
        TaskPlan(
            tasks=[
                task("one", "research"),
                task("two", "research"),
                task("three", "research"),
            ]
        )
    )
    system = PlannerWorkerSystem(
        planner,
        [worker("researcher", {"research": 5}, execute, max_concurrency=2)],
    )

    response = await system.run(
        AllocationRequest(objective="Evaluate the proposal")
    )

    assert max_active == 2
    assert len(response.results) == 3


def test_task_plan_rejects_cycles_and_unknown_dependencies():
    with pytest.raises(ValueError, match="must not contain a cycle"):
        TaskPlan(
            tasks=[
                task("one", "research", dependencies=["two"]),
                task("two", "analysis", dependencies=["one"]),
            ]
        )

    with pytest.raises(ValueError, match="unknown dependencies"):
        TaskPlan(tasks=[task("one", "research", dependencies=["missing"])])


@pytest.mark.asyncio
async def test_planner_rejects_tasks_without_a_capable_worker():
    async def execute(assignment: TaskAssignment) -> str:
        return assignment.task.task_id

    system = PlannerWorkerSystem(
        FixedPlanner(TaskPlan(tasks=[task("research", "research")])),
        [worker("writer", {"writing": 5}, execute)],
    )

    with pytest.raises(ValueError, match="No worker has all required capabilities"):
        await system.run(AllocationRequest(objective="Evaluate the proposal"))
