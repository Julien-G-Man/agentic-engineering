"""Runs inside the container: read files from stdin, run pytest, print JSON.

This process never imports the candidate code. Pytest runs in a child process,
so a crash, hang, or memory blow-up there can still be reported from here.
"""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

OUTPUT_TAIL = 6_000

job = json.load(sys.stdin)
for name, content in job["files"].items():
    Path("/work", name).write_text(content, encoding="utf-8")

log = Path("/tmp/output.txt")
timed_out = False
with log.open("wb") as stream:
    child = subprocess.Popen(
        [
            sys.executable,
            "-B",
            "-m",
            "pytest",
            "-q",
            "--tb=short",
            "-rfE",
            "-p",
            "no:cacheprovider",
            job["test_file"],
        ],
        cwd="/work",
        stdin=subprocess.DEVNULL,
        stdout=stream,
        stderr=subprocess.STDOUT,
        env={**os.environ, "COLUMNS": "200"},
        start_new_session=True,
    )
    try:
        exit_code = child.wait(timeout=job["timeout"])
    except subprocess.TimeoutExpired:
        timed_out = True
        os.killpg(child.pid, signal.SIGKILL)
        exit_code = child.wait()

output = log.read_bytes()[-OUTPUT_TAIL:].decode("utf-8", errors="replace")
print(json.dumps({"exit_code": exit_code, "timed_out": timed_out, "output": output}))
