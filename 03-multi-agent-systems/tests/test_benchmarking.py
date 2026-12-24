import asyncio
from dataclasses import dataclass

import pytest
from multi_agent.benchmarking import (
    WorkerResult,
    build_parallel_graph,
    run_benchmark,
    run_parallel_graph,
    run_sequential,
    run_with_gather,
)


@dataclass
class ConcurrencyTracker:
    active: int = 0
    max_active: int = 0

    async def execute(self, agent_name: str, objective: str) -> WorkerResult:
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            await asyncio.sleep(0.01)
            return WorkerResult(agent_name=agent_name, result=objective)
        finally:
            self.active -= 1


class TrackedWorker:
    def __init__(self, name: str, tracker: ConcurrencyTracker) -> None:
        self.name = name
        self._tracker = tracker

    async def execute(self, objective: str) -> WorkerResult:
        return await self._tracker.execute(self.name, objective)


@pytest.mark.asyncio
async def test_sequential_gather_and_graph_have_expected_concurrency():
    tracker = ConcurrencyTracker()
    workers = (
        TrackedWorker("researcher", tracker),
        TrackedWorker("analyst", tracker),
    )

    await run_sequential(workers, "decision")
    assert tracker.max_active == 1

    tracker.max_active = 0
    await run_with_gather(workers, "decision")
    assert tracker.max_active == 2

    tracker.max_active = 0
    graph = build_parallel_graph(workers)
    execution = await run_parallel_graph(graph, "decision")
    assert tracker.max_active == 2
    assert [result.agent_name for result in execution.results] == [
        "analyst",
        "researcher",
    ]
    assert execution.summary.startswith("analyst:")


@pytest.mark.asyncio
async def test_benchmark_repeats_all_strategies_with_matching_results():
    report = await run_benchmark(runs=2)

    assert set(report.measurements) == {
        "Sequential",
        "asyncio.gather",
        "LangGraph parallel",
    }
    assert all(len(trials) == 2 for trials in report.measurements.values())
    baseline_results = report.measurements["Sequential"][0].results
    assert all(
        trial.results == baseline_results
        for trials in report.measurements.values()
        for trial in trials
    )
    assert report.summaries[0].speedup_vs_sequential == 1.0
