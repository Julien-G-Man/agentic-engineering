"""Start a fix, stop the program, and answer the review later."""

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from suture.graph import FixAgent, RunStateError
from suture.models import CodeDraft, Incident, Plan, Reflection
from suture.sandbox import DockerSandbox
from suture.store import open_checkpoints

DATA = ROOT / ".suture"
BUG = ROOT / "bugs" / "split_bill"

FIX = """def split_bill(total_cents: int, people: int) -> list[int]:
    if people <= 0:
        raise ValueError("people must be positive")
    share, extra = divmod(total_cents, people)
    return [share + 1] * extra + [share] * (people - extra)
"""


class CannedModel:
    """Always gives the right fix, so this demo is about the pause, not the AI."""

    async def complete(self, *, system, user, response_model):
        print(f"  model called for: {response_model.__name__}")
        await asyncio.sleep(5)  # real models are slow; this leaves time for Ctrl+C
        if response_model is Plan:
            return Plan(diagnosis="Cents are lost", approach="Share out the remainder")
        if response_model is Reflection:
            return Reflection(
                why_it_failed="This demo only knows the split_bill fix",
                next_change="Use a real model for other bugs",
            )
        return CodeDraft(python_code=FIX)


def load_incident() -> Incident:
    return Incident(
        error_report=(BUG / "report.txt").read_text(encoding="utf-8"),
        module_name=BUG.name,
        source=(BUG / "source.py").read_text(encoding="utf-8"),
        tests=(BUG / "visible_tests.py").read_text(encoding="utf-8"),
    )


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["start", "show", "approve", "reject"])
    parser.add_argument("incident_id")
    parser.add_argument("--hash", help="the code_hash you reviewed")
    args = parser.parse_args()

    async with open_checkpoints(DATA / "runs.db") as checkpoints:
        agent = FixAgent(
            CannedModel(),
            DockerSandbox(),
            output_dir=DATA / "fixes",
            checkpointer=checkpoints,
        )
        try:
            if args.command == "start":
                await agent.start(args.incident_id, load_incident())
            elif args.command != "show":
                answer = {"action": args.command, "code_hash": args.hash}
                state = await agent.resume(args.incident_id, answer)
                print("status:", state.get("status", "still waiting"))
        except RunStateError as error:
            sys.exit(f"Refused: {error}")

        request = await agent.pending(args.incident_id)
        if request is None:
            print("Nothing is waiting for you.")
            return
        print(f"\nWaiting for you: {request.reason}\n\n{request.source}")
        if request.error:
            print("Your last answer was refused:", request.error)
        print("code_hash:", request.code_hash)


if __name__ == "__main__":
    asyncio.run(main())
