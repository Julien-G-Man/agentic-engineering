from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Incident(Contract):
    """Everything the agent is allowed to know about the bug."""

    error_report: str = Field(min_length=1, max_length=8_000)
    module_name: str = Field(pattern=r"^[a-z_][a-z0-9_]*$")
    source: str = Field(min_length=1, max_length=20_000)
    tests: str = Field(min_length=1, max_length=20_000)


class TestRun(Contract):
    """What happened when some code met some tests."""

    __test__ = False  # tell pytest this is not a test class

    passed: bool
    exit_code: int
    timed_out: bool = False
    failures: list[str] = Field(default_factory=list)
    output: str = ""

    @property
    def fingerprint(self) -> tuple[str, ...]:
        """Identify a failure, so we can tell "same error again" from progress."""
        if self.timed_out:
            return ("timeout",)
        return tuple(sorted(self.failures)) or (f"exit {self.exit_code}",)


# The next three are filled in by the model.
class Plan(Contract):
    diagnosis: str = Field(min_length=1, description="Root cause, in 1-2 sentences")
    approach: str = Field(min_length=1, description="The fix, in 1-3 sentences")


class CodeDraft(Contract):
    python_code: str = Field(
        min_length=1,
        description="The full Python code of the corrected module, not its filename",
    )


class Reflection(Contract):
    why_it_failed: str = Field(min_length=1, description="In 1-2 sentences")
    next_change: str = Field(min_length=1, description="In 1-2 sentences")
    test_dispute: str | None = Field(
        default=None,
        description="Evidence that the test contradicts the error report, else null",
    )


class Attempt(Contract):
    number: int
    source: str
    run: TestRun


class Status(StrEnum):
    FIXED = "fixed"
    NOT_REPRODUCED = "not_reproduced"
    TEST_DISPUTED = "test_disputed"
    OUT_OF_ATTEMPTS = "out_of_attempts"


class FixResult(Contract):
    status: Status
    source: str | None
    plans: list[Plan]
    attempts: list[Attempt]
    reflections: list[Reflection]
