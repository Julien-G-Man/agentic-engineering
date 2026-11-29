import os
import httpx
import asyncio
from openai import AsyncOpenAI
from anthropic import AsyncAnthropic
from helpers import trim_context
from schemas import InferenceRequest, InferenceResponse, Provider


class BaseClient:
    async def generate(self, req: InferenceRequest)-> InferenceResponse:
        ...
    
    
class OllamaClient(BaseClient):
    def __init__(self, base_url="http://localhost:11434"):
        self.http =  httpx.AsyncClient(base_url=base_url, timeout=300)
        
    async def generate(self, req: InferenceRequest):
        payload = {
            "model": req.model or "llama3.2",
            "messages": req.messages,
            "options": {
                "temperature": req.temperature,
                "top_p": req.top_p,
                "num_predict": req.max_tokens
            },
            "think": False,
            "stream": False,
        }
        r = await self.http.post("/api/chat", json=payload)
        r.raise_for_status()
        d = r.json()
        return InferenceResponse(
            text=d["message"]["content"], 
            input_tokens=d.get("prompt_eval_count", 0),
            output_tokens=d.get("eval_count", 0)
        )
        

class OpenAIClient(BaseClient):
    def __init__(self, api_key=None):
        self._client = None
        self._model = "gpt-4o-mini"
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._system_prompt = "You're a conversational agent"
    
    async def generate(self, req: InferenceRequest):
        if self._client is None:
            if not self._api_key:
                raise RuntimeError("OPENAI_API_KEY not set")
            self._client = AsyncOpenAI(api_key=self._api_key)
            
        resp = await self._client.responses.create(
            instructions=self._system_prompt,
            input=trim_context(req.messages, 120000),
            temperature=req.temperature,
            max_output_tokens=req.max_tokens,
        )
        out = [{"role": "assistant", "content": resp.output_text}]
        return InferenceResponse(
            text=resp.output_text,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
        )
        
    async def generate_with_tools(self, req, tools=None):
        if self._client is None:
            if not self._api_key:
                raise RuntimeError("OPENAI_API_KEY not set")
            self._client = AsyncOpenAI(api_key=self._api_key)
        resp = await self._client.responses.create(
            instructions=self._system_prompt,
            input=trim_context(req.messages, 120000),
            temperature=req.temperature,
            max_output_tokens=req.max_tokens,
            tools=tools,
        )
        tool_calls = []
        for item in getattr(resp, "output", []) or []:
            if getattr(item, "type", None) == "function_call":
                tool_calls.append({"name": item.name, "arguments": item.arguments, "call_id": item.call_id})
        return resp.output_text, tool_calls, resp.usage.input_tokens, resp.usage.output_tokens

       
class AnthropicClient(BaseClient):
    def __init__(self):
        self._model = "claude-3-5-sonnet-latest"
        self._api_key = os.getenv("ANTHROPIC_API_KEY", "")
        self._client = None

    async def generate(self, req: InferenceRequest):
        if self._client is None:
            self._client = AsyncAnthropic(api_key=self._api_key)
        system = "\n".join(m["content"] for m in req.messages if m["role"] == "system")
        msgs = [{"role": m["role"], "content": m["content"]} for m in req.messages if m["role"] != "system"]
        resp = await self._client.messages.create(
            model=req.model or self._model,
            system=system or None,
            messages=msgs,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
        )
        text_response = "".join(b.text for b in resp.content if getattr(b, "text", None))
        return InferenceResponse(
            text=text_response,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
        )
        

clients = {
    Provider.ollama: OllamaClient(), 
    Provider.openai: OpenAIClient(),
    Provider.anthropic: AnthropicClient()
}

async def run(req):
    client: BaseClient = clients[req.provider]
    return await client.generate(req)


async def _demo():
    messages = [
        {"role": "assistant", "content": "Call me Jarvis, your helpful AI assistant."},
        {"role": "user", "content": "What is the best way to become a robotics AI Engineer?"}
    ]
    req = InferenceRequest(
        provider="ollama",
        model="llama3.2",
        messages=messages,
        temperature=0.7,
        top_p=1.0,
        max_tokens=512,
    )
    resp = await run(req)
    print("raw:", resp.text)
    from .structured_output import repair_parse
    from schemas import Person
    obj = await repair_parse(resp.text, Person, clients[req.provider], req, "Extract a person", 2)
    print("parsed:", obj)


if __name__ == "__main__":
    asyncio.run(_demo())