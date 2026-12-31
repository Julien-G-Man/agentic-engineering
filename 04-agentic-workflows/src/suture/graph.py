import operator
from pathlib import Path
from pydantic import ValidationError
from typing import Annotated, Literal, TypedDict

from langgraph.types import Command, interrupt
from langgraph.graph import END, START, StateGraph
from suture import prompts
from suture.sandbox import Sandbox
from suture.llm import StructuredModel
from suture.models import (
    Plan,
    Status,
    Lesson,
    Attempt,
    TestRun,
    Decision,
    Incident,
    CodeDraft,
    FixResult,
    Reflection,
    ReviewRequest,
)


ATTEMPTS_PER_HINT = 2


class RunStateError(RuntimeError):
    """The run is not in a state that allows this action."""


class FixState(TypedDict, total=False):
    # Set once, at the start
    incident: Incident
    use_reflection: bool
    human_review: bool
    # Replaced by each new value
    baseline: TestRun
    draft: str
    status: Status
    max_attempts: int
    decision: Decision | None
    review_error: str | None
    # Appended to: the agent's memory of this incident
    plans: Annotated[list[Plan], operator.add]
    attempts: Annotated[list[Attempt], operator.add]
    reflections: Annotated[list[Lesson], operator.add]
    hints: Annotated[list[str], operator.add]


def after_reproduce(state: FixState) -> Literal["plan", "finish"]:
    return "finish" if state["baseline"].passed else "plan"


def stop(state: FixState) -> Literal["ask_human", "finish"]:
    return "ask_human" if state["human_review"] else "finish"


def after_test(state: FixState) -> Literal["reflect", "retry", "ask_human", "finish"]:
    attempts = state["attempts"]
    if attempts[-1].run.passed or len(attempts) >= state["max_attempts"]:
        return stop(state)
    return "reflect" if state["use_reflection"] else "retry"


def best_attempt(attempts: list[Attempt]) -> Attempt:
    """Most tests passed wins. On a tie, take the newer one."""
    return max(attempts, key=lambda item: (item.run.passed_count, item.number))


def is_disputed(state: FixState) -> bool:
    """Accept a dispute only when facts we can check support it."""
    if len(state["attempts"]) < 2 or not state["reflections"]:
        return False
    lesson = state["reflections"][-1]
    dispute = lesson.test_dispute
    if dispute is None or lesson.after_attempt != len(state["attempts"]):
        return False
    only_failure = state["attempts"][-1].run.failed_tests == {dispute.test_name}
    # The quote is real. Compare words only, because the report has line breaks.
    report = " ".join(state["incident"].error_report.split())
    quote = " ".join(dispute.report_quote.split())
    return only_failure and quote in report


def is_stuck(state: FixState) -> bool:
    """The last two attempts failed identically, so another retry is a guess."""
    attempts = state["attempts"]
    return (
        len(attempts) >= 2
        and attempts[-1].run.fingerprint == attempts[-2].run.fingerprint
    )


def choose_next(state: FixState) -> Literal["plan", "write", "ask_human", "finish"]:
    if is_disputed(state):
        return stop(state)
    return "plan" if is_stuck(state) else "write"


def review_request(state: FixState) -> ReviewRequest:
    attempts = state["attempts"]
    shown, dispute = attempts[-1], None
    if shown.run.passed:
        reason = "fix_ready"
    elif is_disputed(state):
        reason, dispute = "test_disputed", state["reflections"][-1].test_dispute
    else:
        reason, shown = "out_of_attempts", best_attempt(attempts)
    return ReviewRequest(
        reason=reason,
        source=shown.source,
        code_hash=shown.code_hash,
        test_output=shown.run.output,
        dispute=dispute,
        error=state.get("review_error"),
    )


def check_decision(request: ReviewRequest, answer: object) -> Decision:
    """Turn a human's answer into a valid decision, or raise ValueError."""
    decision = Decision.model_validate(answer)
    if decision.action == "hint" and not decision.hint:
        raise ValueError("A hint needs some text")
    if decision.action == "approve":
        if request.reason == "out_of_attempts":
            raise ValueError("There is no working fix to approve")
        if decision.code_hash != request.code_hash:
            raise ValueError("The approval is for a different version of the code")
    return decision


def after_human(state: FixState) -> Literal["ask_human", "write", "apply", "finish"]:
    if state["review_error"]:
        return "ask_human"
    action = state["decision"].action
    if action == "hint":
        return "write"
    if action == "approve" and state["attempts"][-1].run.passed:
        return "apply"
    return "finish"


def build_graph(
    model: StructuredModel, sandbox: Sandbox, output_dir: Path, checkpointer=None
):
    async def run_tests(incident: Incident, source: str) -> TestRun:
        return await sandbox.run(
            module_name=incident.module_name, source=source, tests=incident.tests
        )

    async def reproduce(state: FixState) -> dict:
        incident = state["incident"]
        return {"baseline": await run_tests(incident, incident.source)}

    async def plan(state: FixState) -> dict:
        parts = [prompts.incident_text(state["incident"], state["hints"])]
        if state["attempts"]:
            parts += [
                prompts.plan_text(state["plans"][-1]),
                prompts.attempt_text(state["attempts"][-1]),
                prompts.reflections_text(state["reflections"], state["attempts"]),
                "This plan keeps failing the same way. Choose a different approach.",
            ]
        else:
            output = prompts.test_output(state["baseline"].output)
            parts.append(prompts.data("test output", output))
        new_plan = await model.complete(
            system=prompts.PLAN, user="\n\n".join(parts), response_model=Plan
        )
        return {"plans": [new_plan]}

    async def write(state: FixState) -> dict:
        parts = [
            prompts.incident_text(state["incident"], state["hints"]),
            prompts.plan_text(state["plans"][-1]),
        ]
        if state["attempts"]:
            attempts = state["attempts"]
            parts.append(prompts.history_text(best_attempt(attempts), attempts[-1]))
        if state["reflections"]:
            parts.append(
                prompts.reflections_text(state["reflections"], state["attempts"])
            )
        draft = await model.complete(
            system=prompts.WRITE, user="\n\n".join(parts), response_model=CodeDraft
        )
        return {"draft": draft.python_code}

    async def test(state: FixState) -> dict:
        run = await run_tests(state["incident"], state["draft"])
        number = len(state["attempts"]) + 1
        return {"attempts": [Attempt(number=number, source=state["draft"], run=run)]}

    async def reflect(state: FixState) -> dict:
        parts = [
            prompts.incident_text(state["incident"], state["hints"]),
            prompts.plan_text(state["plans"][-1]),
            prompts.attempt_text(state["attempts"][-1]),
        ]
        if state["reflections"]:
            parts.append(
                prompts.reflections_text(state["reflections"], state["attempts"])
            )
        reflection = await model.complete(
            system=prompts.REFLECT, user="\n\n".join(parts), response_model=Reflection
        )
        lesson = Lesson(after_attempt=len(state["attempts"]), **reflection.model_dump())
        return {"reflections": [lesson]}

    def retry(state: FixState) -> dict:
        """Plain retry: no lesson is written down. Exists so we can compare."""
        return {}

    def ask_human(state: FixState) -> dict:
        # This node runs again from the top on resume, so it must change nothing
        # in the outside world. That is what the separate apply node is for.
        request = review_request(state)
        answer = interrupt(request.model_dump(mode="json"))
        try:
            decision = check_decision(request, answer)
        except ValidationError:
            return {"review_error": "action must be approve, reject or hint"}
        except ValueError as error:
            return {"review_error": str(error)}
        update = {"decision": decision, "review_error": None}
        if decision.action == "hint":
            update["hints"] = [decision.hint]
            update["max_attempts"] = len(state["attempts"]) + ATTEMPTS_PER_HINT
        return update

    def apply(state: FixState) -> dict:
        attempt = state["attempts"][-1]
        name = f"{state['incident'].module_name}-{attempt.code_hash[:12]}.py"
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / name).write_text(attempt.source, encoding="utf-8")
        return {}

    def finish(state: FixState) -> dict:
        if state["baseline"].passed:
            return {"status": Status.NOT_REPRODUCED}
        fixed, disputed = state["attempts"][-1].run.passed, is_disputed(state)
        if not fixed and not disputed:
            return {"status": Status.OUT_OF_ATTEMPTS}
        decision = state["decision"]
        if decision and decision.action == "reject":
            return {"status": Status.REJECTED}
        return {"status": Status.FIXED if fixed else Status.TEST_DISPUTED}

    graph = StateGraph(FixState)

    nodes = (reproduce, plan, write, test, reflect, retry, ask_human, apply, finish)

    for node in nodes:
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "reproduce")
    graph.add_conditional_edges("reproduce", after_reproduce)
    graph.add_edge("plan", "write")
    graph.add_edge("write", "test")
    graph.add_conditional_edges("test", after_test)
    graph.add_conditional_edges("reflect", choose_next)
    graph.add_conditional_edges("retry", choose_next)
    graph.add_conditional_edges("ask_human", after_human)
    graph.add_edge("apply", "finish")
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=checkpointer)


class FixAgent:
    def __init__(
        self,
        model: StructuredModel,
        sandbox: Sandbox,
        *,
        output_dir=Path("suture-output"),
        checkpointer=None,
    ) -> None:
        self.graph = build_graph(model, sandbox, output_dir, checkpointer)

    @staticmethod
    def initial_state(
        incident: Incident,
        *,
        max_attempts: int = 4,
        use_reflection: bool = True,
        human_review: bool = False,
    ) -> FixState:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        return {
            "incident": incident,
            "max_attempts": max_attempts,
            "use_reflection": use_reflection,
            "human_review": human_review,
            "decision": None,
            "review_error": None,
            "plans": [],
            "attempts": [],
            "reflections": [],
            "hints": [],
        }

    @staticmethod
    def result(state: FixState) -> FixResult:
        fixed = state["status"] is Status.FIXED
        return FixResult(
            status=state["status"],
            source=state["attempts"][-1].source if fixed else None,
            plans=state["plans"],
            attempts=state["attempts"],
            reflections=state["reflections"],
        )

    async def fix(self, incident: Incident, **options) -> FixResult:
        state = await self.graph.ainvoke(
            self.initial_state(incident, **options), {"recursion_limit": 100}
        )
        return self.result(state)

    async def start(self, incident_id: str, incident: Incident, **options) -> FixState:
        """Run until the agent finishes or needs a human."""
        config = self._config(incident_id)
        if (await self.graph.aget_state(config)).values:
            raise RunStateError(f"{incident_id} has already been started")
        state = self.initial_state(incident, human_review=True, **options)
        return await self.graph.ainvoke(state, config)

    async def pending(self, incident_id: str) -> ReviewRequest | None:
        """What this run is waiting for a human to answer, if anything."""
        snapshot = await self.graph.aget_state(self._config(incident_id))
        if not snapshot.interrupts:
            return None
        return ReviewRequest.model_validate(snapshot.interrupts[0].value)

    async def resume(self, incident_id: str, answer: dict) -> FixState:
        """Continue a paused run with the human's answer."""
        if await self.pending(incident_id) is None:
            raise RunStateError(f"{incident_id} is not waiting for a human")
        return await self.graph.ainvoke(
            Command(resume=answer), self._config(incident_id)
        )

    async def saved_state(self, incident_id: str) -> FixState:
        """The latest saved state, or an empty dict if there is no such run."""
        return (await self.graph.aget_state(self._config(incident_id))).values

    async def incident_ids(self) -> set[str]:
        """Every saved run. Reads all checkpoints: fine for hundreds of runs."""
        return {
            saved.config["configurable"]["thread_id"]
            async for saved in self.graph.checkpointer.alist(None)
        }

    @staticmethod
    def _config(incident_id: str) -> dict:
        return {"configurable": {"thread_id": incident_id}, "recursion_limit": 100}
