from agents import Agent, Runner
from multi_agent.comparison import (
    ANALYSIS_INSTRUCTIONS,
    MODEL_NAME,
    RESEARCH_INSTRUCTIONS,
    PipelineRun,
    ResearchPipelineRequest,
    build_analysis_prompt,
    build_research_prompt,
    measure_run,
)


class AgentsSDKComparison:
    name = "OpenAI Agents SDK"

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self._researcher = Agent(
            name="Researcher",
            instructions=RESEARCH_INSTRUCTIONS,
            model=model_name,
        )
        self._analyst = Agent(
            name="Analyst",
            instructions=ANALYSIS_INSTRUCTIONS,
            model=model_name,
        )

    async def run(self, request: ResearchPipelineRequest) -> PipelineRun:
        async def execute() -> tuple[str, int, int, int]:
            research_result = await Runner.run(
                self._researcher,
                build_research_prompt(request),
            )
            analysis_result = await Runner.run(
                self._analyst,
                build_analysis_prompt(request, str(research_result.final_output)),
            )
            usage = [
                research_result.context_wrapper.usage,
                analysis_result.context_wrapper.usage,
            ]
            return (
                str(analysis_result.final_output),
                sum(item.requests for item in usage),
                sum(item.input_tokens for item in usage),
                sum(item.output_tokens for item in usage),
            )

        return await measure_run(framework=self.name, operation=execute)

    async def close(self) -> None:
        return None
