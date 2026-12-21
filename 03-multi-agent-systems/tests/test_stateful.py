import pytest
from multi_agent.stateful import StatefulDecisionSupport
from multi_agent.models.stateful import (
    ResearchFinding,
    StatefulAnalysisRequest,
    VerificationResult,
)


class ScriptedResearcher:
    def __init__(self, rounds: list[list[ResearchFinding]]) -> None:
        self.rounds = iter(rounds)
        self.calls: list[dict[str, object]] = []

    async def research(
        self,
        *,
        question: str,
        tasks: list[str],
        existing_findings: list[ResearchFinding],
    ) -> list[ResearchFinding]:
        self.calls.append(
            {
                "question": question,
                "tasks": tasks,
                "existing_findings": existing_findings,
            }
        )
        return next(self.rounds)


class ScriptedVerifier:
    def __init__(self, results: list[VerificationResult]) -> None:
        self.results = iter(results)
        self.findings_seen: list[list[ResearchFinding]] = []

    async def verify(
        self,
        *,
        question: str,
        findings: list[ResearchFinding],
    ) -> VerificationResult:
        self.findings_seen.append(list(findings))
        return next(self.results)


def finding(content: str) -> ResearchFinding:
    return ResearchFinding(
        source=f"source for {content}",
        content=content,
        relevance_score=0.8,
    )


@pytest.mark.asyncio
async def test_graph_replans_and_accumulates_shared_state_until_verified():
    researcher = ScriptedResearcher(
        [[finding("Initial evidence")], [finding("Corroborating evidence")]]
    )
    verifier = ScriptedVerifier(
        [
            VerificationResult(
                sufficient=False,
                gaps=["independent corroboration"],
                rationale="The first finding needs confirmation.",
            ),
            VerificationResult(
                sufficient=True,
                rationale="The second source corroborates the first.",
            ),
        ]
    )
    system = StatefulDecisionSupport(researcher, verifier)

    response = await system.answer(
        StatefulAnalysisRequest(
            question="Evaluate the proposal",
            max_research_rounds=3,
        )
    )

    assert response.research_rounds == 2
    assert len(response.plans) == 2
    assert "independent corroboration" in researcher.calls[1]["tasks"][0]
    assert len(verifier.findings_seen[1]) == 2
    assert {item.content for item in response.findings} == {
        "Initial evidence",
        "Corroborating evidence",
    }
    assert response.verification.sufficient is True
    assert "Evidence was judged sufficient" in response.answer


@pytest.mark.asyncio
async def test_graph_stops_at_round_limit_when_evidence_is_still_insufficient():
    researcher = ScriptedResearcher(
        [[finding("First result")], [finding("Second result")], [finding("Unused")]]
    )
    verifier = ScriptedVerifier(
        [
            VerificationResult(
                sufficient=False,
                gaps=["more evidence"],
                rationale="One round is not enough.",
            ),
            VerificationResult(
                sufficient=False,
                gaps=["more evidence"],
                rationale="The evidence is still incomplete.",
            ),
        ]
    )
    system = StatefulDecisionSupport(researcher, verifier)

    response = await system.answer(
        StatefulAnalysisRequest(
            question="Evaluate the proposal",
            max_research_rounds=2,
        )
    )

    assert response.research_rounds == 2
    assert len(researcher.calls) == 2
    assert response.verification.sufficient is False
    assert "remained insufficient after 2 research round(s)" in response.answer


def test_request_bounds_research_rounds():
    with pytest.raises(ValueError):
        StatefulAnalysisRequest(
            question="Evaluate the proposal",
            max_research_rounds=0,
        )
