"""Watch the agent fix one bug, step by step."""

import argparse
import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from suture.graph import FixAgent
from suture.llm import OllamaModel
from suture.models import Incident
from suture.sandbox import DockerSandbox


def describe(node: str, update: dict) -> str:
    if node == "reproduce":
        run = update["baseline"]
        return "tests already pass" if run.passed else f"bug confirmed: {run.failures}"
    if node == "plan":
        plan = update["plans"][0]
        return f"{plan.diagnosis}\n  approach: {plan.approach}"
    if node == "write":
        return "\n" + update["draft"]
    if node == "test":
        run = update["attempts"][0].run
        return "PASSED" if run.passed else f"FAILED: {list(run.fingerprint)}"
    if node == "reflect":
        lesson = update["reflections"][0]
        return f"{lesson.why_it_failed}\n  next: {lesson.next_change}"
    return str((update or {}).get("status", ""))


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bug", nargs="?", default="split_bill")
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--no-reflection", action="store_true")
    args = parser.parse_args()

    bug = ROOT / "bugs" / args.bug
    incident = Incident(
        error_report=(bug / "report.txt").read_text(encoding="utf-8"),
        module_name=args.bug,
        source=(bug / "source.py").read_text(encoding="utf-8"),
        tests=(bug / "visible_tests.py").read_text(encoding="utf-8"),
    )
    model, sandbox = OllamaModel(args.model), DockerSandbox()
    agent = FixAgent(model, sandbox)
    state = agent.initial_state(
        incident,
        max_attempts=args.max_attempts,
        use_reflection=not args.no_reflection,
    )
    started = time.perf_counter()
    try:
        async for mode, chunk in agent.graph.astream(
            state, {"recursion_limit": 100}, stream_mode=["updates", "values"]
        ):
            if mode == "values":
                state = chunk
                continue
            for node, update in chunk.items():
                elapsed = time.perf_counter() - started
                print(f"[{elapsed:5.0f}s] {node}: {describe(node, update)}", flush=True)
    finally:
        await model.close()

    result = agent.result(state)
    if result.source:
        # The agent never saw these tests. They catch fixes that only fit the
        # visible examples.
        hidden = await sandbox.run(
            module_name=incident.module_name,
            source=result.source,
            tests=(bug / "hidden_tests.py").read_text(encoding="utf-8"),
        )
        print(f"hidden tests: {'PASSED' if hidden.passed else 'FAILED'}")
        if not hidden.passed:
            print(hidden.output)


if __name__ == "__main__":
    asyncio.run(main())
