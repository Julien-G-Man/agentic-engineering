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

