import argparse
import asyncio
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from multi_agent.comparison.common import (
    MODEL_NAME,
    ResearchPipelineRequest,
)
from multi_agent.comparison.langgraph import LangGraphComparison


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare the same two-stage agent workflow across frameworks."
    )
    parser.add_argument("--runs", type=int, default=3, help="Runs per framework.")
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL", MODEL_NAME))
    parser.add_argument(
        "--topic",
        default="Should a small team adopt a multi-agent workflow?",
    )
    parser.add_argument(
        "--source-notes",
        default=(
            "Notes from a pilot: dividing a broad task into specialist work "
            "made it easier to review evidence. The pilot also required extra "
            "model calls and coordination. It did not measure long-term "
            "maintenance cost or reliability under failures."
        ),
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least 1")
    return args


def print_results(results) -> None:
    print("\nMeasured averages (one model, sequential two-agent workflow):")
    print(
        f"{'Framework':<22} {'latency s':>11} {'requests':>10} "
        f"{'input tokens':>14} {'output tokens':>15} {'total tokens':>14}"
    )
    for framework, runs in results.items():
        print(
            f"{framework:<22} "
            f"{statistics.mean(item.elapsed_seconds for item in runs):>11.2f} "
            f"{statistics.mean(item.model_requests for item in runs):>10.1f} "
            f"{statistics.mean(item.input_tokens for item in runs):>14.1f} "
            f"{statistics.mean(item.output_tokens for item in runs):>15.1f} "
            f"{statistics.mean(item.total_tokens for item in runs):>14.1f}"
        )

    print("\nMedian end-to-end latency:")
    for framework, runs in results.items():
        median = statistics.median(item.elapsed_seconds for item in runs)
        print(f"- {framework}: {median:.2f}s")

    print("\nOne answer per framework (qualitative comparison):")
    for framework, runs in results.items():
        print(f"\n[{framework}]\n{runs[0].answer}")


async def main() -> None:
    args = parse_args()
    try:
        from multi_agent.comparison.agents_sdk import AgentsSDKComparison
        from multi_agent.comparison.crewai import CrewAIComparison
    except ImportError as error:
        raise RuntimeError(
            "Run this benchmark using its isolated Python 3.13 project: "
            "'uv run --project 03-multi-agent-systems/day19 --python 3.13 "
            "python 03-multi-agent-systems/scripts/day19_benchmark.py'."
        ) from error
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY before running this paid benchmark.")

    pipelines = [
        LangGraphComparison(model_name=args.model),
        AgentsSDKComparison(model_name=args.model),
        CrewAIComparison(model_name=args.model),
    ]
    results = {pipeline.name: [] for pipeline in pipelines}
    request = ResearchPipelineRequest(
        topic=args.topic,
        source_notes=args.source_notes,
    )

    try:
        for iteration in range(args.runs):
            ordered_pipelines = pipelines[iteration % len(pipelines) :] + pipelines[
                : iteration % len(pipelines)
            ]
            for pipeline in ordered_pipelines:
                results[pipeline.name].append(await pipeline.run(request))
    finally:
        for pipeline in pipelines:
            await pipeline.close()

    print_results(results)


if __name__ == "__main__":
    asyncio.run(main())
