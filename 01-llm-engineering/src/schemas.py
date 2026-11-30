from enum import Enum
from pydantic import BaseModel

class AgentRequest(BaseModel):
    query: str
    provider: str = "ollama"
    model: str = "llama3.2"
    use_tools: bool = False


class Provider(str, Enum):
    openai = "openai"
    anthropic = "anthropic"
    ollama = "ollama"


class InferenceRequest(BaseModel):
    provider: Provider
    model: str
    messages: list[dict]
    temperature: float = 0.7
    top_p: float = 1.0
    max_tokens: int = 512


class InferenceResponse(BaseModel):
    text: str
    input_tokens: int
    output_tokens: int
    tool_calls: list[dict] = []


class Person(BaseModel):
    name: str
    age: int
