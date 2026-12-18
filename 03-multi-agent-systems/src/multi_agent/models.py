from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class DecisionSupportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str = Field(min_length=1, max_length=4_000)

    @field_validator("question")
    @classmethod
    def normalize_question(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Question must not be empty")
        return value


class AgentAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent: str = Field(min_length=1)
    task: str = Field(min_length=1, max_length=4_000)

    @field_validator("agent", "task")
    @classmethod
    def normalize_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Value must not be empty")
        return value


class SupervisorPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    assignments: list[AgentAssignment] = Field(min_length=1)

    @model_validator(mode="after")
    def require_unique_agents(self) -> "SupervisorPlan":
        agent_names = [assignment.agent for assignment in self.assignments]
        if len(agent_names) != len(set(agent_names)):
            raise ValueError("Each agent may only be assigned once")
        return self


class AgentFinding(BaseModel):
    model_config = ConfigDict(extra="forbid")

    agent: str
    task: str
    finding: str = Field(min_length=1)


class DecisionSupportResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    plan: SupervisorPlan
    findings: list[AgentFinding]
    answer: str
