import asyncio
import operator
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Annotated, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph


@dataclass(frozen=True)
class WorkerResult:
    agent_name: str
    result: str


class AsyncWorker(Protocol):
    name: str

    async def execute(self, objective: str) -> WorkerResult:
        ...


@dataclass(frozen=True)
class SimulatedWorker:
    name: str
    delay_seconds: float

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("Worker name must not be empty")
        if self.delay_seconds < 0:
            raise ValueError("Worker delay must not be negative")

    async def execute(self, objective: str) -> WorkerResult:
        await asyncio.sleep(self.delay_seconds)
        return WorkerResult(
            agent_name=self.name,
            result=f"Processed objective: {objective}",
        )


class ParallelState(TypedDict, total=False):
    objective: str
    results: Annotated[list[WorkerResult], operator.add]
    summary: str


@dataclass(frozen=True)
class ParallelExecution:
    results: tuple[WorkerResult, ...]
    summary: str


@dataclass(frozen=True)
class BenchmarkMeasurement:
    elapsed_seconds: float
    results: tuple[WorkerResult, ...]


@dataclass(frozen=True)
class StrategySummary:
    strategy: str
    mean_seconds: float
    median_seconds: float
    speedup_vs_sequential: float


@dataclass(frozen=True)
class BenchmarkReport:
    measurements: dict[str, list[BenchmarkMeasurement]]
    summaries: tuple[StrategySummary, ...]


def default_workers() -> tuple[SimulatedWorker, ...]:
    return (
        SimulatedWorker("researcher", 0.12),
        SimulatedWorker("analyst", 0.20),
        SimulatedWorker("verifier", 0.16),
    )


def _validate_workers(workers: Sequence[AsyncWorker]) -> None:
    if len(workers) < 2:
        raise ValueError("At least two independent workers are required")
    names = [worker.name for worker in workers]
    if any(not name.strip() for name in names):
        raise ValueError("Worker names must not be empty")
    if len(names) != len(set(names)):
        raise ValueError("Worker names must be unique")


def _ordered_results(results: Sequence[WorkerResult]) -> tuple[WorkerResult, ...]:
    return tuple(sorted(results, key=lambda result: result.agent_name))


async def run_sequential(
    workers: Sequence[AsyncWorker],
    objective: str,
) -> tuple[WorkerResult, ...]:
    _validate_workers(workers)
    results = []
    for worker in workers:
        results.append(await worker.execute(objective))
    return _ordered_results(results)


async def run_with_gather(
    workers: Sequence[AsyncWorker],
    objective: str,
) -> tuple[WorkerResult, ...]:
    _validate_workers(workers)
    results = await asyncio.gather(
        *(worker.execute(objective) for worker in workers)
    )
    return _ordered_results(results)


def build_parallel_graph(
    workers: Sequence[AsyncWorker],
) -> CompiledStateGraph:
    """Build a fan-out/join graph with one independent node per worker."""
    _validate_workers(workers)
    graph = StateGraph(ParallelState)
    node_names = []

    for index, worker in enumerate(workers):
        node_name = f"worker_{index}"
        node_names.append(node_name)

        async def execute(
            state: ParallelState,
            registered_worker: AsyncWorker = worker,
        ) -> dict[str, list[WorkerResult]]:
            result = await registered_worker.execute(state["objective"])
            return {"results": [result]}

        graph.add_node(node_name, execute)
        graph.add_edge(START, node_name)

    def aggregate(state: ParallelState) -> dict[str, str]:
        ordered = _ordered_results(state["results"])
        return {
            "summary": "\n".join(
                f"{result.agent_name}: {result.result}" for result in ordered
            )
        }

    graph.add_node("aggregate", aggregate)
    graph.add_edge(node_names, "aggregate")
    graph.add_edge("aggregate", END)
    return graph.compile()


async def run_parallel_graph(
    graph: CompiledStateGraph,
    objective: str,
) -> ParallelExecution:
    state = await graph.ainvoke({"objective": objective, "results": []})
    return ParallelExecution(
        results=_ordered_results(state["results"]),
        summary=state["summary"],
    )


async def run_benchmark(
    *,
    runs: int = 5,
    objective: str = "Assess whether the team should run a multi-agent pilot.",
    workers: Sequence[AsyncWorker] | None = None,
) -> BenchmarkReport:
    if runs < 1:
        raise ValueError("runs must be at least one")
    selected_workers = tuple(workers) if workers is not None else default_workers()
    _validate_workers(selected_workers)

    graph = build_parallel_graph(selected_workers)

    async def sequential() -> tuple[WorkerResult, ...]:
        return await run_sequential(selected_workers, objective)

    async def gathered() -> tuple[WorkerResult, ...]:
        return await run_with_gather(selected_workers, objective)

    async def graphed() -> tuple[WorkerResult, ...]:
        result = await run_parallel_graph(graph, objective)
        return result.results

    strategies: list[
        tuple[str, Callable[[], Awaitable[tuple[WorkerResult, ...]]]]
    ] = [
        ("Sequential", sequential),
        ("asyncio.gather", gathered),
        ("LangGraph parallel", graphed),
    ]
    measurements = {name: [] for name, _ in strategies}

    for run_index in range(runs):
        rotation = run_index % len(strategies)
        ordered_strategies = strategies[rotation:] + strategies[:rotation]
        for name, execute in ordered_strategies:
            started = perf_counter()
            results = await execute()
            measurements[name].append(
                BenchmarkMeasurement(
                    elapsed_seconds=perf_counter() - started,
                    results=results,
                )
            )

    baseline = measurements["Sequential"]
    for name, trials in measurements.items():
        for trial_index, trial in enumerate(trials):
            if trial.results != baseline[trial_index].results:
                raise RuntimeError(
                    f"{name} produced different results in run {trial_index + 1}"
                )

    sequential_median = median(
        trial.elapsed_seconds for trial in baseline
    )
    summaries = tuple(
        StrategySummary(
            strategy=name,
            mean_seconds=mean(trial.elapsed_seconds for trial in trials),
            median_seconds=median(trial.elapsed_seconds for trial in trials),
            speedup_vs_sequential=(
                sequential_median
                / median(trial.elapsed_seconds for trial in trials)
            ),
        )
        for name, trials in measurements.items()
    )
    return BenchmarkReport(measurements=measurements, summaries=summaries)


def save_latency_plot(
    summaries: Sequence[StrategySummary],
    output_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [summary.strategy for summary in summaries]
    medians = [summary.median_seconds for summary in summaries]
    figure, axis = plt.subplots()
    bars = axis.bar(labels, medians)
    axis.bar_label(bars, fmt="%.3f s")
    axis.set_ylabel("Median end-to-end latency (seconds)")
    axis.set_title("Sequential versus parallel agent execution")
    axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)
