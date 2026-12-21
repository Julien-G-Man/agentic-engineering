from collections.abc import Sequence

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class AllocationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: str = Field(min_length=1, max_length=4_000)

    @field_validator("objective")
    @classmethod
    def normalize_objective(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Objective must not be empty")
        return value


class PlannedTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,80}$")
    description: str = Field(min_length=1, max_length=2_000)
    required_capabilities: list[str] = Field(min_length=1)
    dependencies: list[str] = Field(default_factory=list)
    priority: int = Field(default=3, ge=1, le=5)

    @field_validator("description")
    @classmethod
    def normalize_description(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Task description must not be empty")
        return value

    @field_validator("required_capabilities")
    @classmethod
    def normalize_capabilities(cls, values: list[str]) -> list[str]:
        normalized = [value.strip().casefold() for value in values]
        if any(not value for value in normalized):
            raise ValueError("Required capabilities must not be empty")
        if len(normalized) != len(set(normalized)):
            raise ValueError("Required capabilities must be unique")
        return normalized

    @field_validator("dependencies")
    @classmethod
    def require_unique_dependencies(cls, values: list[str]) -> list[str]:
        if len(values) != len(set(values)):
            raise ValueError("Task dependencies must be unique")
        return values


class TaskPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tasks: list[PlannedTask] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def validate_dependency_graph(self) -> "TaskPlan":
        task_ids = {task.task_id for task in self.tasks}
        if len(task_ids) != len(self.tasks):
            raise ValueError("Task IDs must be unique")

        children: dict[str, list[str]] = {task_id: [] for task_id in task_ids}
        remaining_dependencies: dict[str, int] = {}
        for task in self.tasks:
            unknown = set(task.dependencies) - task_ids
            if unknown:
                raise ValueError(
                    f"Task '{task.task_id}' has unknown dependencies: "
                    + ", ".join(sorted(unknown))
                )
            if task.task_id in task.dependencies:
                raise ValueError(f"Task '{task.task_id}' cannot depend on itself")
            remaining_dependencies[task.task_id] = len(task.dependencies)
            for dependency in task.dependencies:
                children[dependency].append(task.task_id)

        ready = [
            task_id
            for task_id, count in remaining_dependencies.items()
            if count == 0
        ]
        visited = 0
        while ready:
            task_id = ready.pop()
            visited += 1
            for child in children[task_id]:
                remaining_dependencies[child] -= 1
                if remaining_dependencies[child] == 0:
                    ready.append(child)

        if visited != len(self.tasks):
            raise ValueError("Task dependencies must not contain a cycle")
        return self


class WorkerProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    worker_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    capabilities: dict[str, int] = Field(min_length=1)
    max_concurrency: int = Field(default=1, ge=1, le=32)

    @field_validator("capabilities")
    @classmethod
    def validate_capabilities(cls, values: dict[str, int]) -> dict[str, int]:
        normalized: dict[str, int] = {}
        for capability, level in values.items():
            name = capability.strip().casefold()
            if not name:
                raise ValueError("Capability names must not be empty")
            if name in normalized:
                raise ValueError("Capability names must be unique")
            if not 1 <= level <= 5:
                raise ValueError("Capability levels must be between 1 and 5")
            normalized[name] = level
        return normalized

    @model_validator(mode="after")
    def reserve_graph_node_names(self) -> "WorkerProfile":
        if self.worker_id in {"plan", "allocate", "finalize", "__start__", "__end__"}:
            raise ValueError(f"'{self.worker_id}' is reserved for a graph node")
        return self


class TaskResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str
    worker_id: str
    result: str = Field(min_length=1, max_length=4_000)

    @field_validator("result")
    @classmethod
    def normalize_result(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Worker result must not be empty")
        return value


class TaskAssignment(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task: PlannedTask
    worker_id: str
    bid_score: float
    bid_rationale: str
    dependency_results: list[TaskResult] = Field(default_factory=list)


class AllocationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    objective: str
    plan: TaskPlan
    assignments: list[TaskAssignment]
    results: list[TaskResult]
    answer: str

