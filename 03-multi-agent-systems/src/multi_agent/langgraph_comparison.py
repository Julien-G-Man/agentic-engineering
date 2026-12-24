from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from multi_agent.comparison import (
    ANALYSIS_INSTRUCTIONS,
    RESEARCH_INSTRUCTIONS,
    OpenAITextModel,
    PipelineRun,
    ResearchPipelineRequest,
    TextModel,
    build_analysis_prompt,
    build_research_prompt,
    measure_run,
)


class ResearchPipelineState(TypedDict, total=False):
    topic: str
    source_notes: str
    research_notes: str
    answer: str
    model_requests: int
    input_tokens: int
    output_tokens: int


class LangGraphComparison:
    name = "LangGraph"

    def __init__(
        self,
        model_name: str,
        model: TextModel | None = None,
    ) -> None:
        self._model = model or OpenAITextModel(model_name)
        graph = StateGraph(ResearchPipelineState)
        graph.add_node("research", self._research)
        graph.add_node("analyze", self._analyze)
        graph.add_edge(START, "research")
        graph.add_edge("research", "analyze")
        graph.add_edge("analyze", END)
        self._graph = graph.compile()

    async def _research(self, state: ResearchPipelineState) -> dict[str, object]:
        request = ResearchPipelineRequest(
            topic=state["topic"],
            source_notes=state["source_notes"],
        )
        call = await self._model.complete(
            instructions=RESEARCH_INSTRUCTIONS,
            prompt=build_research_prompt(request),
        )
        return {
            "research_notes": call.text,
            "model_requests": 1,
            "input_tokens": call.input_tokens,
            "output_tokens": call.output_tokens,
        }

    async def _analyze(self, state: ResearchPipelineState) -> dict[str, object]:
        request = ResearchPipelineRequest(
            topic=state["topic"],
            source_notes=state["source_notes"],
        )
        call = await self._model.complete(
            instructions=ANALYSIS_INSTRUCTIONS,
            prompt=build_analysis_prompt(request, state["research_notes"]),
        )
        return {
            "answer": call.text,
            "model_requests": state["model_requests"] + 1,
            "input_tokens": state["input_tokens"] + call.input_tokens,
            "output_tokens": state["output_tokens"] + call.output_tokens,
        }

    async def run(self, request: ResearchPipelineRequest) -> PipelineRun:
        async def execute() -> tuple[str, int, int, int]:
            result = await self._graph.ainvoke(
                {
                    "topic": request.topic,
                    "source_notes": request.source_notes,
                    "model_requests": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                }
            )
            return (
                result["answer"],
                result["model_requests"],
                result["input_tokens"],
                result["output_tokens"],
            )

        return await measure_run(framework=self.name, operation=execute)

    async def close(self) -> None:
        close = getattr(self._model, "close", None)
        if close is not None:
            await close()
