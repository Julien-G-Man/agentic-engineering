from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

ModelT = TypeVar("ModelT", bound=BaseModel)


class ModelOutputError(RuntimeError):
    """The model did not return usable structured output."""


def describe_fields(response_model: type[BaseModel]) -> str:
    """Explain the expected JSON in words.

    Ollama uses the schema to constrain the output, but does not show it to the
    model, so without this the model has to guess what each field means.
    """
    lines = [
        f"- {name}: {field.description or 'required'}"
        for name, field in response_model.model_fields.items()
    ]
    return "Reply with a JSON object with these fields:\n" + "\n".join(lines)


class StructuredModel(Protocol):
    async def complete(
        self, *, system: str, user: str, response_model: type[ModelT]
    ) -> ModelT: ...


class OllamaModel:
    def __init__(
        self,
        model: str = "qwen3.5:4b",
        base_url: str = "http://localhost:11434",
        context_tokens: int = 4_096,
        max_output_tokens: int = 1_024,
    ) -> None:
        self.model = model
        self.options = {
            "temperature": 0,
            "num_ctx": context_tokens,
            "num_predict": max_output_tokens,
        }
        self._client = httpx.AsyncClient(base_url=base_url, timeout=600)

    async def complete(
        self, *, system: str, user: str, response_model: type[ModelT]
    ) -> ModelT:
        response = await self._client.post(
            "/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": f"{system}\n\n{describe_fields(response_model)}",
                    },
                    {"role": "user", "content": user},
                ],
                "format": response_model.model_json_schema(),
                "options": self.options,
                "think": False,
                "stream": False,
            },
        )
        response.raise_for_status()
        try:
            return response_model.model_validate_json(
                response.json()["message"]["content"]
            )
        except ValidationError as error:
            raise ModelOutputError(
                f"{self.model} returned an invalid {response_model.__name__}: {error}"
            ) from error

    async def close(self) -> None:
        await self._client.aclose()
