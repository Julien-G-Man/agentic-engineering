import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from multi_agent.benchmarking import run_benchmark, save_latency_plot


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare sequential, asyncio.gather, and LangGraph parallel work."
        )
    )
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Save a median-latency chart in the assets directory.",
    )
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be at least one")
    return args


async def main() -> None:
    args = parse_args()
    report = await run_benchmark(runs=args.runs)
    workers = ", ".join(
        f"{name}={delay:.2f}s"
        for name, delay in (
            ("researcher", 0.12),
            ("analyst", 0.20),
            ("verifier", 0.16),
        )
    )
    print("Controlled async workers (no model/API calls)")
    print(f"Simulated worker delays: {workers}")
    print(f"Runs per strategy: {args.runs}\n")
    print(
        f"{'Strategy':<22} {'mean s':>10} {'median s':>10} "
        f"{'speedup':>10}"
    )
    for summary in report.summaries:
        print(
            f"{summary.strategy:<22} "
            f"{summary.mean_seconds:>10.3f} "
            f"{summary.median_seconds:>10.3f} "
            f"{summary.speedup_vs_sequential:>9.2f}x"
        )

    if args.plot:
        output_path = (
            Path(__file__).resolve().parents[2]
            / "assets"
            / "day21_latency.png"
        )
        save_latency_plot(report.summaries, output_path)
        print(f"\nSaved median-latency chart to {output_path}")


if __name__ == "__main__":
    asyncio.run(main())
