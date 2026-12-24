import argparse
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "day20" / "src"),
)

import uvicorn
from a2a_lesson.service import create_agent_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Day 20 A2A agent.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    endpoint_url = f"http://{args.host}:{args.port}/a2a"
    app = create_agent_app(endpoint_url)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
