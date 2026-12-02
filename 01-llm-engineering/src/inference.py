import os
import json
import httpx
from pathlib import Path
from dotenv import load_dotenv
from openai import AsyncOpenAI
from anthropic import AsyncAnthropic
from .helpers import trim_context
from .schemas import InferenceRequest, InferenceResponse, Provider

load_dotenv(Path(__file__).parent.parent.parent / ".env")

class BaseClient:
    async def generate(self, req: InferenceRequest, tools=None)-> InferenceResponse:
        ...
        
    
class OllamaClient(BaseClient):
    def __init__(self, base_url="http://localhost:11434"):
        self.http =  httpx.AsyncClient(base_url=base_url, timeout=300)
        
    async def generate(self, req: InferenceRequest, tools=None):
        payload = {
            "model": req.model or "llama3.2",
            "messages": req.messages,
            "options": {
                "temperature": req.temperature,
                "top_p": req.top_p,
                "num_predict": req.max_tokens
            },
            "tools": tools or [],
            "think": False,
            "stream": False,
        }
        r = await self.http.post("/api/chat", json=payload)
        r.raise_for_status()
        d: dict[str, dict] = r.json()
        msg = d.get("message", {})
        tool_calls = []
        for i, tc in enumerate(msg.get("tool_calls", []) or []):
            fn = tc.get("function", {})
            tool_calls.append({"name": fn.get("name"), "arguments": fn.get("arguments", "{}"), "call_id": str(i)})
        return InferenceResponse(
            text=msg.get("content", ""),
            input_tokens=d.get("prompt_eval_count", 0),
            output_tokens=d.get("eval_count", 0),
            tool_calls=tool_calls,
        )
        

class OpenAIClient(BaseClient):
    def __init__(self):
        self._client = None
        self._model = "gpt-4o-mini"
        self._api_key = os.getenv("OPENAI_API_KEY")

    async def generate(self, req: InferenceRequest, tools=None):
        if self._client is None:
            if not self._api_key:
                raise RuntimeError("OPENAI_API_KEY not set")
            self._client = AsyncOpenAI(api_key=self._api_key)

        resp = await self._client.responses.create(
            model=req.model or self._model,
            input=trim_context(req.messages, 120000),
            temperature=req.temperature,
            max_output_tokens=req.max_tokens,
            tools=tools,
        )
        tool_calls = []
        for item in getattr(resp, "output", []) or []:
            if getattr(item, "type", None) == "function_call":
                tool_calls.append({"name": item.name, "arguments": item.arguments, "call_id": item.call_id})
        return InferenceResponse(
            text=resp.output_text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            tool_calls=tool_calls,
        )


class AnthropicClient(BaseClient):
    def __init__(self):
        self._model = "claude-3-5-sonnet-latest"
        self._api_key = os.getenv("ANTHROPIC_API_KEY", "")
        self._client = None

    async def generate(self, req: InferenceRequest, tools=None):
        if self._client is None:
            self._client = AsyncAnthropic(api_key=self._api_key)
        system = "\n".join(m["content"] for m in req.messages if m["role"] == "system")
        msgs = [{"role": m["role"], "content": m["content"]} for m in req.messages if m["role"] != "system"]
        anthropic_tools = []
        for t in tools or []:
            fn = t.get("function", {})
            anthropic_tools.append({
                "name": fn.get("name"),
                "description": fn.get("description", ""),
                "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
            })
        resp = await self._client.messages.create(
            model=req.model or self._model,
            system=system or None,
            messages=msgs,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
            tools=anthropic_tools or None,
        )
        text_response = "".join(b.text for b in resp.content if getattr(b, "text", None))
        tool_calls = []
        for b in resp.content:
            if getattr(b, "type", None) == "tool_use":
                tool_calls.append({"name": b.name, "arguments": json.dumps(b.input), "call_id": b.id})
        return InferenceResponse(
            text=text_response,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            tool_calls=tool_calls,
        )


clients = {
    Provider.ollama: OllamaClient(), 
    Provider.openai: OpenAIClient(),
    Provider.anthropic: AnthropicClient()
}

async def run(req):
    client: BaseClient = clients[req.provider]
    return await client.generate(req)

