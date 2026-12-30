import operator
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from suture import prompts
from suture.llm import StructuredModel
from suture.models import (
    Attempt,
    CodeDraft,
    FixResult,
    Incident,
    Plan,
    Reflection,
    Status,
    TestRun,
)
from suture.sandbox import Sandbox


class FixState(TypedDict, total=False):
    # Set once, at the start
    incident: Incident
    max_attempts: int
    use_reflection: bool
    # Replaced by each new value
    baseline: TestRun
    draft: str
    status: Status
    # Appended to: the agent's memory of this incident
    plans: Annotated[list[Plan], operator.add]
    attempts: Annotated[list[Attempt], operator.add]
    reflections: Annotated[list[Reflection], operator.add]


def after_reproduce(state: FixState) -> Literal["plan", "finish"]:
    return "finish" if state["baseline"].passed else "plan"


def after_test(state: FixState) -> Literal["reflect", "retry", "finish"]:
    attempts = state["attempts"]
    if attempts[-1].run.passed or len(attempts) >= state["max_attempts"]:
        return "finish"
    return "reflect" if state["use_reflection"] else "retry"


def best_attempt(attempts: list[Attempt]) -> Attempt:
    """Most tests passed wins. On a tie, take the newer one."""
    return max(attempts, key=lambda item: (item.run.passed_count, item.number))


def is_disputed(state: FixState) -> bool:
    """Accept a dispute only when facts we can check support it."""
    if len(state["attempts"]) < 2 or not state["reflections"]:
        return False
    dispute = state["reflections"][-1].test_dispute
    if dispute is None:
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


def choose_next(state: FixState) -> Literal["plan", "write", "finish"]:
    if is_disputed(state):
        return "finish"
    return "plan" if is_stuck(state) else "write"


def build_graph(model: StructuredModel, sandbox: Sandbox):
    async def run_tests(incident: Incident, source: str) -> TestRun:
        return await sandbox.run(
            module_name=incident.module_name, source=source, tests=incident.tests
        )

    async def reproduce(state: FixState) -> dict:
        incident = state["incident"]
        return {"baseline": await run_tests(incident, incident.source)}

    async def plan(state: FixState) -> dict:
        parts = [prompts.incident_text(state["incident"])]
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
            prompts.incident_text(state["incident"]),
            prompts.plan_text(state["plans"][-1]),
        ]
        if state["attempts"]:
            attempts = state["attempts"]
            parts.append(prompts.history_text(best_attempt(attempts), attempts[-1]))
        if state["reflections"]:
            parts.append(prompts.reflections_text(state["reflections"], state["attempts"]))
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
            prompts.incident_text(state["incident"]),
            prompts.plan_text(state["plans"][-1]),
            prompts.attempt_text(state["attempts"][-1]),
        ]
        if state["reflections"]:
            parts.append(prompts.reflections_text(state["reflections"], state["attempts"]))
        reflection = await model.complete(
            system=prompts.REFLECT, user="\n\n".join(parts), response_model=Reflection
        )
        return {"reflections": [reflection]}

    def retry(state: FixState) -> dict:
        """Plain retry: no lesson is written down. Exists so we can compare."""
        return {}

    def finish(state: FixState) -> dict:
        if state["baseline"].passed:
            return {"status": Status.NOT_REPRODUCED}
        if state["attempts"][-1].run.passed:
            return {"status": Status.FIXED}
        if is_disputed(state):
            return {"status": Status.TEST_DISPUTED}
        return {"status": Status.OUT_OF_ATTEMPTS}

    graph = StateGraph(FixState)
    for node in (reproduce, plan, write, test, reflect, retry, finish):
        graph.add_node(node.__name__, node)
    graph.add_edge(START, "reproduce")
    graph.add_conditional_edges("reproduce", after_reproduce)
    graph.add_edge("plan", "write")
    graph.add_edge("write", "test")
    graph.add_conditional_edges("test", after_test)
    graph.add_conditional_edges("reflect", choose_next)
    graph.add_conditional_edges("retry", choose_next)
    graph.add_edge("finish", END)
    return graph.compile()


class FixAgent:
    def __init__(self, model: StructuredModel, sandbox: Sandbox) -> None:
        self.graph = build_graph(model, sandbox)

    @staticmethod
    def initial_state(
        incident: Incident, *, max_attempts: int = 4, use_reflection: bool = True
    ) -> FixState:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        return {
            "incident": incident,
            "max_attempts": max_attempts,
            "use_reflection": use_reflection,
            "plans": [],
            "attempts": [],
            "reflections": [],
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
