import operator
from collections.abc import Sequence
from typing import Annotated, Literal, Protocol, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, ConfigDict, Field, field_validator


class StatefulAnalysisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4_000)
    max_research_rounds: int = Field(default=2, ge=1, le=5)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be empty")
        return value


class ResearchFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1, max_length=4_000)
    relevance_score: float = Field(ge=0, le=1)

    @field_validator("source", "content")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty")
        return value


class VerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sufficient: bool
    gaps: list[str] = Field(default_factory=list)
    rationale: str = Field(min_length=1, max_length=2_000)

    @field_validator("gaps", mode="before")
    @classmethod
    def normalize_gaps(cls, value: list[str]) -> list[str]:
        return [gap.strip() for gap in value if gap.strip()]

    @field_validator("rationale")
    @classmethod
    def normalize_rationale(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Rationale must not be empty")
        return value


class StatefulAnalysisResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    research_rounds: int
    plans: list[list[str]]
    findings: list[ResearchFinding]
    verification: VerificationResult
    answer: str


class Researcher(Protocol):
    async def research(
        self,
        *,
        question: str,
        tasks: list[str],
        existing_findings: list[ResearchFinding],
    ) -> Sequence[ResearchFinding]:
        """Return new findings for the current tasks."""
        ...


class Verifier(Protocol):
    async def verify(
        self,
        *,
        question: str,
        findings: list[ResearchFinding],
    ) -> VerificationResult:
        """Decide whether the accumulated findings answer the question."""
        ...


class StatefulAnalysisState(TypedDict, total=False):
    question: str
    max_research_rounds: int
    research_rounds: int
    current_tasks: list[str]
    plans: Annotated[list[list[str]], operator.add]
    findings: Annotated[list[ResearchFinding], operator.add]
    verification: VerificationResult
    answer: str


def build_stateful_analysis_graph(
    researcher: Researcher,
    verifier: Verifier,
):
    graph = StateGraph(StatefulAnalysisState)

    def plan(state: StatefulAnalysisState) -> dict[str, object]:
        verification = state.get("verification")
        if verification is None:
            tasks = [f"Find evidence that helps answer: {state['question']}"]
        elif verification.gaps:
            tasks = [f"Investigate this unresolved gap: {gap}" for gap in verification.gaps]
        else:
            tasks = ["Find additional independent evidence for the question"]
        return {"current_tasks": tasks, "plans": [tasks]}

    async def research(state: StatefulAnalysisState) -> dict[str, object]:
        new_findings = await researcher.research(
            question=state["question"],
            tasks=state["current_tasks"],
            existing_findings=state["findings"],
        )
        validated_findings = [
            ResearchFinding.model_validate(finding) for finding in new_findings
        ]
        return {
            "findings": validated_findings,
            "research_rounds": state["research_rounds"] + 1,
        }

    async def verify(state: StatefulAnalysisState) -> dict[str, VerificationResult]:
        result = await verifier.verify(
            question=state["question"],
            findings=state["findings"],
        )
        return {"verification": VerificationResult.model_validate(result)}

    def choose_next_step(
        state: StatefulAnalysisState,
    ) -> Literal["plan", "finalize"]:
        if (
            state["verification"].sufficient
            or state["research_rounds"] >= state["max_research_rounds"]
        ):
            return "finalize"
        return "plan"

    def finalize(state: StatefulAnalysisState) -> dict[str, str]:
        findings_text = "\n".join(
            f"- {finding.content} (source: {finding.source})"
            for finding in state["findings"]
        )
        if state["verification"].sufficient:
            answer = f"Evidence was judged sufficient:\n{findings_text}"
        elif findings_text:
            answer = (
                "Evidence remained insufficient after "
                f"{state['research_rounds']} research round(s):\n{findings_text}"
            )
        else:
            answer = (
                "No findings were collected, and the available evidence is "
                "insufficient to answer the question."
            )
        return {"answer": answer}

    graph.add_node("plan", plan)
    graph.add_node("research", research)
    graph.add_node("verify", verify)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "plan")
    graph.add_edge("plan", "research")
    graph.add_edge("research", "verify")
    graph.add_conditional_edges(
        "verify",
        choose_next_step,
        {"plan": "plan", "finalize": "finalize"},
    )
    graph.add_edge("finalize", END)
    return graph.compile()


class StatefulDecisionSupport:
    def __init__(self, researcher: Researcher, verifier: Verifier) -> None:
        self._graph = build_stateful_analysis_graph(researcher, verifier)

    async def answer(
        self,
        request: StatefulAnalysisRequest,
    ) -> StatefulAnalysisResponse:
        result = await self._graph.ainvoke(
            {
                "question": request.question,
                "max_research_rounds": request.max_research_rounds,
                "research_rounds": 0,
                "plans": [],
                "findings": [],
            }
        )
        return StatefulAnalysisResponse(
            question=request.question,
            research_rounds=result["research_rounds"],
            plans=result["plans"],
            findings=result["findings"],
            verification=result["verification"],
            answer=result["answer"],
        )
