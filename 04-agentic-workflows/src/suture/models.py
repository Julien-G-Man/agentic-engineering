import hashlib
from enum import StrEnum
from typing import Literal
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
    passed_count: int = 0
    failures: list[str] = Field(default_factory=list)
    output: str = ""

    @property
    def fingerprint(self) -> tuple[str, ...]:
        """Identify a failure, so we can tell "same error again" from progress."""
        if self.timed_out:
            return ("timeout",)
        return tuple(sorted(self.failures)) or (f"exit {self.exit_code}",)

    @property
    def failed_tests(self):
        """Just the test names: "test_x.py::test_a - assert 1 == 2" -> "test_a"."""
        return {
            failure.split("::", 1)[1].split(" - ")[0].split("[")[0]
            for failure in self.failures
            if "::" in failure
        }


# The next three are filled in by the model.
class Plan(Contract):
    diagnosis: str = Field(min_length=1, description="Root cause, in 1-2 sentences")
    approach: str = Field(min_length=1, description="The fix, in 1-3 sentences")


class CodeDraft(Contract):
    python_code: str = Field(
        min_length=1,
        description="The full Python code of the corrected module, not its filename",
    )


class TestDispute(Contract):
    __test__ = False

    test_name: str = Field(min_length=1)
    report_quote: str = Field(min_length=15)
    explanation: str = Field(min_length=1)


class Reflection(Contract):
    why_it_failed: str = Field(min_length=1, description="In 1-2 sentences")
    next_change: str = Field(min_length=1, description="In 1-2 sentences")
    test_dispute: TestDispute | None = Field(
        default=None,
        description=(
            "Usually null. Only if a test contradicts the error report: test_name, "
            "report_quote (copied exactly from the report) and explanation"
        ),
    )


class Lesson(Reflection):
    """A reflection, plus which attempt it was written about."""

    after_attempt: int


class Attempt(Contract):
    number: int
    source: str
    run: TestRun

    @property
    def code_hash(self) -> str:
        return hashlib.sha256(self.source.encode()).hexdigest()


class ReviewRequest(Contract):
    """What a human sees when Suture stops to ask."""

    reason: Literal["fix_ready", "test_disputed", "out_of_attempts"]
    source: str
    code_hash: str
    test_output: str
    dispute: TestDispute | None = None
    error: str | None = None


class Answer(Contract):
    """What the human answers."""

    action: Literal["approve", "reject", "hint"]
    code_hash: str | None = None
    hint: str | None = Field(default=None, min_length=1, max_length=2_000)


class Decision(Answer):
    """An answer, plus who gave it."""

    reviewer: str | None = None


class Status(StrEnum):
    FIXED = "fixed"
    NOT_REPRODUCED = "not_reproduced"
    TEST_DISPUTED = "test_disputed"
    REJECTED = "rejected"
    OUT_OF_ATTEMPTS = "out_of_attempts"


class FixResult(Contract):
    status: Status
    source: str | None
    plans: list[Plan]
    attempts: list[Attempt]
    reflections: list[Lesson]
