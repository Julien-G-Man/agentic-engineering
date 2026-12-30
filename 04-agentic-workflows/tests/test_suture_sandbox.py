"""Real-container tests. They are skipped when Docker or the image is missing."""

import subprocess

import pytest
from suture.sandbox import IMAGE, DockerSandbox, SandboxError, interpret


def image_available() -> bool:
    try:
        return (
            subprocess.run(
                ["docker", "image", "inspect", IMAGE],
                check=False,
                capture_output=True,
                timeout=20,
            ).returncode
            == 0
        )
    except (OSError, subprocess.TimeoutExpired):
        return False


needs_docker = pytest.mark.skipif(
    not image_available(), reason=f"Docker image {IMAGE} is not available"
)
TESTS = "from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"
GOOD = "def add(a, b):\n    return a + b\n"


async def run(source: str, tests: str = TESTS, timeout: float = 10):
    return await DockerSandbox(timeout=timeout).run(
        module_name="calc", source=source, tests=tests
    )


@needs_docker
@pytest.mark.asyncio
async def test_correct_code_passes_and_wrong_code_reports_the_failing_test():
    assert (await run(GOOD)).passed
    result = await run("def add(a, b):\n    return a - b\n")
    assert not result.passed
    assert "test_add" in result.failures[0]


@needs_docker
@pytest.mark.asyncio
async def test_exiting_early_with_success_does_not_count_as_passing():
    result = await run("import os\nos._exit(0)\n")
    assert result.exit_code == 0
    assert not result.passed


@needs_docker
@pytest.mark.asyncio
async def test_infinite_loop_is_stopped():
    result = await run("def add(a, b):\n    while True: pass\n", timeout=3)
    assert result.timed_out and not result.passed
    assert result.fingerprint == ("timeout",)


@needs_docker
@pytest.mark.asyncio
async def test_memory_hog_is_a_code_failure_not_a_sandbox_failure():
    result = await run("def add(a, b):\n    return len(bytearray(10**9))\n")
    assert not result.passed


@needs_docker
@pytest.mark.asyncio
async def test_code_has_no_network_no_root_and_no_writable_system():
    tests = """
import os, socket, pytest

def test_network():
    with pytest.raises(OSError):
        socket.create_connection(("1.1.1.1", 53), timeout=2)

def test_user():
    assert os.getuid() != 0

def test_filesystem():
    with pytest.raises(OSError):
        open("/opt/runner.py", "w")
"""
    result = await run(GOOD, tests=tests)
    assert result.passed, result.output


@needs_docker
@pytest.mark.asyncio
async def test_missing_image_is_a_sandbox_error():
    with pytest.raises(SandboxError):
        await DockerSandbox(image="suture-no-such-image").run(
            module_name="calc", source=GOOD, tests=TESTS
        )


def test_skipping_a_test_does_not_count_as_passing():
    raw = {"exit_code": 0, "timed_out": False, "output": "1 passed, 1 skipped in 0.01s"}
    assert not interpret(raw, expected_tests=2).passed
    assert interpret(raw, expected_tests=1).passed


def test_partial_passes_are_counted():
    raw = {"exit_code": 1, "timed_out": False, "output": "2 failed, 1 passed in 0.03s"}
    result = interpret(raw, expected_tests=3)
    assert result.passed_count == 1
    assert not result.passed
