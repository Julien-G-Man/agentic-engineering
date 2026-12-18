import asyncio

from multi_agent.allocation import (
    AllocationRequest,
    PlannedTask,
    PlannerWorkerSystem,
    TaskAssignment,
    TaskPlan,
    WorkerProfile,
    WorkerRegistration,
)


class DemoPlanner:
    async def decompose(self, objective, workers):
        worker_names = ", ".join(worker.worker_id for worker in workers)
        print(f"Planner sees these workers: {worker_names}")
        return TaskPlan(
            tasks=[
                PlannedTask(
                    task_id="research",
                    description="Collect evidence relevant to the objective.",
                    required_capabilities=["research"],
                    priority=5,
                ),
                PlannedTask(
                    task_id="analyze",
                    description="Analyze the evidence and identify implications.",
                    required_capabilities=["analysis"],
                    dependencies=["research"],
                    priority=4,
                ),
                PlannedTask(
                    task_id="recommend",
                    description="Turn the analysis into a concise recommendation.",
                    required_capabilities=["writing"],
                    dependencies=["analyze"],
                    priority=3,
                ),
            ]
        )


async def research(assignment: TaskAssignment) -> str:
    return f"Evidence gathered for: {assignment.task.description}"


async def analyze(assignment: TaskAssignment) -> str:
    source = assignment.dependency_results[0].result
    return f"Analysis based on prior result: {source}"


async def write_recommendation(assignment: TaskAssignment) -> str:
    source = assignment.dependency_results[0].result
    return f"Recommendation based on analysis: {source}"


async def main() -> None:
    system = PlannerWorkerSystem(
        planner=DemoPlanner(),
        workers=[
            WorkerRegistration(
                profile=WorkerProfile(
                    worker_id="researcher",
                    capabilities={"research": 5, "analysis": 2},
                ),
                execute=research,
            ),
            WorkerRegistration(
                profile=WorkerProfile(
                    worker_id="analyst",
                    capabilities={"analysis": 5, "research": 2},
                ),
                execute=analyze,
            ),
            WorkerRegistration(
                profile=WorkerProfile(
                    worker_id="writer",
                    capabilities={"writing": 5},
                ),
                execute=write_recommendation,
            ),
        ],
    )
    response = await system.run(
        AllocationRequest(
            objective="Assess whether our team should adopt a multi-agent workflow."
        )
    )

    print("\nTask assignments:")
    for assignment in response.assignments:
        print(
            f"- {assignment.task.task_id} -> {assignment.worker_id} "
            f"(bid {assignment.bid_score:.2f}: {assignment.bid_rationale})"
        )
    print(f"\nFinal result:\n{response.answer}")


if __name__ == "__main__":
    asyncio.run(main())
