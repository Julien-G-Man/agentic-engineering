"""Serve the approval API on this computer only."""

import argparse
import asyncio
import contextlib
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uvicorn
from day23_review import DATA, CannedModel
from dotenv import load_dotenv
from suture.api import create_app
from suture.graph import FixAgent
from suture.llm import OllamaModel
from suture.sandbox import DockerSandbox
from suture.store import open_checkpoints


def load_reviewers() -> dict[str, str]:
    """Read SUTURE_REVIEWERS, for example "ama:token1,kofi:token2"."""
    load_dotenv(ROOT.parent / ".env")
    pairs = os.environ.get("SUTURE_REVIEWERS", "").split(",")
    return dict(pair.strip().split(":", 1) for pair in pairs if ":" in pair)


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", help="an Ollama model; default: the canned fix")
    args = parser.parse_args()

    async with open_checkpoints(DATA / "runs.db") as checkpoints:
        agent = FixAgent(
            OllamaModel(args.model) if args.model else CannedModel(),
            DockerSandbox(),
            output_dir=DATA / "fixes",
            checkpointer=checkpoints,
        )
        app = create_app(agent, load_reviewers())
        await uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=8023)).serve()


if __name__ == "__main__":
    with contextlib.suppress(KeyboardInterrupt):  # Ctrl+C is the normal way out
        asyncio.run(main())
