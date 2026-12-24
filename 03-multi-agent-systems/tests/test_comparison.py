import pytest
from multi_agent.comparison.common import (
    ANALYSIS_INSTRUCTIONS,
    RESEARCH_INSTRUCTIONS,
    ModelCall,
    ResearchPipelineRequest,
)
from multi_agent.comparison.langgraph import LangGraphComparison


class FakeTextModel:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def complete(self, *, instructions: str, prompt: str) -> ModelCall:
        self.calls.append((instructions, prompt))
        if instructions == RESEARCH_INSTRUCTIONS:
            return ModelCall(
                text="The pilot improved reviewability but added coordination.",
                input_tokens=100,
                output_tokens=20,
            )
        return ModelCall(
            text="The notes suggest a cautious pilot, while maintenance remains unknown.",
            input_tokens=130,
            output_tokens=25,
        )


@pytest.mark.asyncio
async def test_langgraph_comparison_passes_research_into_analysis_and_tracks_usage():
    model = FakeTextModel()
    pipeline = LangGraphComparison("test-model", model=model)

    result = await pipeline.run(
        ResearchPipelineRequest(
            topic="Adoption decision",
            source_notes="The pilot improved reviewability.",
        )
    )

    assert [instructions for instructions, _ in model.calls] == [
        RESEARCH_INSTRUCTIONS,
        ANALYSIS_INSTRUCTIONS,
    ]
    assert "The pilot improved reviewability but added coordination." in model.calls[1][1]
    assert result.model_requests == 2
    assert result.input_tokens == 230
    assert result.output_tokens == 45
    assert result.total_tokens == 275
    assert result.answer.startswith("The notes suggest")


def test_comparison_request_rejects_empty_source_notes():
    with pytest.raises(ValueError):
        ResearchPipelineRequest(topic="A decision", source_notes=" ")
