import ast
import asyncio
import json
import re
import uuid
from typing import Protocol

from suture.models import TestRun

IMAGE = "suture-sandbox:latest"


class SandboxError(RuntimeError):
    """The sandbox itself broke, so we learned nothing about the code."""


class Sandbox(Protocol):
    async def run(self, *, module_name: str, source: str, tests: str) -> TestRun: ...


def count_tests(tests: str) -> int:
    return sum(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name.startswith("test")
        for node in ast.walk(ast.parse(tests))
    )


def interpret(raw: dict, expected_tests: int) -> TestRun:
    output = raw["output"]
    # Exit code 0 is not enough: a module calling os._exit(0) on import would
    # also produce it. Pytest must also report every test as passed.
    summary = re.findall(
        r"^(?:\d+ failed, )?(\d+) passed.* in [\d.]+s", output, flags=re.MULTILINE
    )
    passed_count = int(summary[-1]) if summary else 0
    passed = (
        raw["exit_code"] == 0
        and not raw["timed_out"]
        and passed_count >= max(expected_tests, 1)
    )
    return TestRun(
        passed=passed,
        exit_code=raw["exit_code"],
        timed_out=raw["timed_out"],
        passed_count=passed_count,
        failures=re.findall(r"^(?:FAILED|ERROR) (.+)$", output, flags=re.MULTILINE),
        output=output,
    )


class DockerSandbox:
    """Run each attempt in a fresh container that is deleted afterwards."""

    def __init__(self, image: str = IMAGE, timeout: float = 10) -> None:
        self.image = image
        self.timeout = timeout

    def command(self, name: str) -> list[str]:
        return [
            "docker", "run", "--rm", "--interactive", "--name", name,
            "--pull", "never",
            "--network", "none",
            "--read-only",
            "--tmpfs", "/work:size=16m,mode=1777",
            "--tmpfs", "/tmp:size=16m,mode=1777",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--memory", "256m", "--memory-swap", "256m",
            "--cpus", "1", "--pids-limit", "64",
            self.image,
        ]  # fmt: skip

    async def run(self, *, module_name: str, source: str, tests: str) -> TestRun:
        test_file = f"test_{module_name}.py"
        job = {
            "files": {f"{module_name}.py": source, test_file: tests},
            "test_file": test_file,
            "timeout": self.timeout,
        }
        name = f"suture-{uuid.uuid4().hex[:12]}"
        try:
            process = await asyncio.create_subprocess_exec(
                *self.command(name),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as error:
            raise SandboxError("The docker command was not found") from error

        try:
            # The runner enforces the real limit; this one catches a stuck Docker.
            stdout, stderr = await asyncio.wait_for(
                process.communicate(json.dumps(job).encode()), self.timeout + 30
            )
        except (TimeoutError, asyncio.CancelledError) as error:
            await self._remove(name)
            if isinstance(error, asyncio.CancelledError):
                raise
            raise SandboxError("Docker did not respond in time") from error

        try:
            raw = json.loads(stdout)
        except json.JSONDecodeError as error:
            detail = stderr.decode(errors="replace").strip()[-500:]
            raise SandboxError(
                f"Sandbox exited with {process.returncode}: {detail}"
            ) from error
        return interpret(raw, count_tests(tests))

    @staticmethod
    async def _remove(name: str) -> None:
        process = await asyncio.create_subprocess_exec(
            "docker", "rm", "--force", name,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )  # fmt: skip
        await process.wait()
