import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from multi_agent.stateful import (
    ResearchFinding,
    StatefulAnalysisRequest,
    StatefulDecisionSupport,
    VerificationResult,
)  # noqa: E402


class DemoResearcher:
    async def research(
        self,
        *,
        question: str,
        tasks: list[str],
        existing_findings: list[ResearchFinding],
    ) -> list[ResearchFinding]:
        if not existing_findings:
            return [
                ResearchFinding(
                    source="Example study",
                    content=f"Initial finding related to: {question}",
                    relevance_score=0.6,
                )
            ]
        return [
            ResearchFinding(
                source="Independent review",
                content=f"Follow-up evidence for: {tasks[0]}",
                relevance_score=0.9,
            )
        ]


class DemoVerifier:
    async def verify(
        self,
        *,
        question: str,
        findings: list[ResearchFinding],
    ) -> VerificationResult:
        if len(findings) < 2:
            return VerificationResult(
                sufficient=False,
                gaps=["independent corroboration"],
                rationale="Only one relevant finding is available.",
            )
        return VerificationResult(
            sufficient=True,
            rationale=f"Two findings provide enough context for: {question}",
        )


async def main() -> None:
    system = StatefulDecisionSupport(DemoResearcher(), DemoVerifier())
    response = await system.answer(
        StatefulAnalysisRequest(
            question="What evidence supports this decision?",
            max_research_rounds=3,
        )
    )

    for round_number, tasks in enumerate(response.plans, start=1):
        print(f"Plan {round_number}: {tasks}")
    print(f"\nVerification: {response.verification.model_dump()}")
    print(f"\nAnswer:\n{response.answer}")


if __name__ == "__main__":
    asyncio.run(main())
