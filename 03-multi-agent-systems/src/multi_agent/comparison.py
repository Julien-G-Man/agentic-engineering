import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from time import perf_counter
from typing import Protocol

from openai import AsyncOpenAI
from pydantic import BaseModel, ConfigDict, Field, field_validator

MODEL_NAME = "gpt-4o-mini"


class ResearchPipelineRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topic: str = Field(min_length=1, max_length=1_000)
    source_notes: str = Field(min_length=1, max_length=8_000)

    @field_validator("topic", "source_notes")
    @classmethod
    def normalize_nonempty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty")
        return value


@dataclass(frozen=True)
class ModelCall:
    text: str
    input_tokens: int
    output_tokens: int


class TextModel(Protocol):
    async def complete(self, *, instructions: str, prompt: str) -> ModelCall:
        ...


class OpenAITextModel:
    def __init__(
        self,
        model: str = MODEL_NAME,
        client: AsyncOpenAI | None = None,
    ) -> None:
        if client is None and not os.getenv("OPENAI_API_KEY"):
            raise RuntimeError("OPENAI_API_KEY is required for the Day 19 benchmark")
        self.model = model
        self._owns_client = client is None
        self._client = client or AsyncOpenAI()

    async def complete(self, *, instructions: str, prompt: str) -> ModelCall:
        response = await self._client.responses.create(
            model=self.model,
            instructions=instructions,
            input=prompt,
        )
        if not response.output_text:
            raise ValueError("OpenAI returned an empty response")
        if response.usage is None:
            raise ValueError("OpenAI response did not include token usage")
        return ModelCall(
            text=response.output_text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    async def close(self) -> None:
        if self._owns_client:
            await self._client.close()


class ComparisonPipeline(Protocol):
    name: str

    async def run(self, request: ResearchPipelineRequest) -> "PipelineRun":
        ...

    async def close(self) -> None:
        ...


class PipelineRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    framework: str
    answer: str
    elapsed_seconds: float = Field(ge=0)
    model_requests: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


RESEARCH_INSTRUCTIONS = (
    "You are a careful research assistant. Extract only useful facts from the "
    "provided source notes about the topic. Do not invent facts or add outside "
    "knowledge. State when the notes do not contain enough information."
)

ANALYSIS_INSTRUCTIONS = (
    "You are a decision analyst. Use only the supplied research notes to "
    "explain the relevant evidence, limitations, and a cautious conclusion. "
    "Do not invent sources or facts."
)


def build_research_prompt(request: ResearchPipelineRequest) -> str:
    return (
        f"Topic: {request.topic}\n\n"
        f"Source notes:\n{request.source_notes}\n\n"
        "Extract the facts relevant to the topic and note any important gaps."
    )


def build_analysis_prompt(
    request: ResearchPipelineRequest,
    research_notes: str,
) -> str:
    return (
        f"Topic: {request.topic}\n\n"
        f"Source notes:\n{request.source_notes}\n\n"
        f"Research notes:\n{research_notes}\n\n"
        "Give a concise evidence-based assessment and recommendation. "
        "Separate supported points from uncertainty."
    )


async def measure_run(
    *,
    framework: str,
    operation: Callable[[], Awaitable[tuple[str, int, int, int]]],
) -> PipelineRun:
    started = perf_counter()
    answer, model_requests, input_tokens, output_tokens = await operation()
    return PipelineRun(
        framework=framework,
        answer=answer,
        elapsed_seconds=perf_counter() - started,
        model_requests=model_requests,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
    )
