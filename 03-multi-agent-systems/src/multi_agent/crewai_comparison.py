from crewai import LLM, Agent, Crew, Process, Task
from multi_agent.comparison import (
    ANALYSIS_INSTRUCTIONS,
    MODEL_NAME,
    RESEARCH_INSTRUCTIONS,
    PipelineRun,
    ResearchPipelineRequest,
    measure_run,
)


class CrewAIComparison:
    name = "CrewAI"

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        llm = LLM(model=f"openai/{model_name}", temperature=0)
        self._researcher = Agent(
            role="Researcher",
            goal="Extract relevant evidence from the source notes without adding facts.",
            backstory=RESEARCH_INSTRUCTIONS,
            llm=llm,
            verbose=False,
            allow_delegation=False,
        )
        self._analyst = Agent(
            role="Decision analyst",
            goal="Make a cautious recommendation grounded in the supplied evidence.",
            backstory=ANALYSIS_INSTRUCTIONS,
            llm=llm,
            verbose=False,
            allow_delegation=False,
        )
        self._research_task = Task(
            description=(
                "For the topic {topic}, extract relevant facts from these "
                "source notes:\n\n{source_notes}"
            ),
            expected_output=(
                "Concise research notes with relevant facts and any evidence gaps."
            ),
            agent=self._researcher,
        )
        self._analysis_task = Task(
            description=(
                "For {topic}, analyze the source notes and the research task "
                "output. State what is supported, what is uncertain, and make "
                "a cautious recommendation.\n\nSource notes:\n{source_notes}"
            ),
            expected_output=(
                "A concise evidence-based assessment that separates support "
                "from uncertainty."
            ),
            agent=self._analyst,
            context=[self._research_task],
        )
        self._crew = Crew(
            agents=[self._researcher, self._analyst],
            tasks=[self._research_task, self._analysis_task],
            process=Process.sequential,
            verbose=False,
            memory=False,
            tracing=False,
        )

    async def run(self, request: ResearchPipelineRequest) -> PipelineRun:
        async def execute() -> tuple[str, int, int, int]:
            result = await self._crew.kickoff_async(
                inputs={
                    "topic": request.topic,
                    "source_notes": request.source_notes,
                }
            )
            usage = result.token_usage
            return (
                str(result.raw),
                usage.successful_requests,
                usage.prompt_tokens,
                usage.completion_tokens,
            )

        return await measure_run(framework=self.name, operation=execute)

    async def close(self) -> None:
        return None
