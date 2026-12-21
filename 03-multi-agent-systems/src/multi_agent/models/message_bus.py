from uuid import UUID, uuid4
from datetime import datetime
from typing import Any, Literal
from datetime import UTC, datetime
from pydantic import BaseModel, ConfigDict, Field, field_validator


class AgentMessage(BaseModel):
    """A validated message envelope sent between agents."""

    model_config = ConfigDict(extra="forbid")

    message_id: UUID = Field(default_factory=uuid4)
    task_id: str = Field(min_length=1, max_length=128)
    sender: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    recipient: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    message_type: Literal["task", "result", "status", "error"]
    payload: dict[str, Any]
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @field_validator("task_id")
    @classmethod
    def normalize_task_id(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("task_id must not be empty")
        return value
