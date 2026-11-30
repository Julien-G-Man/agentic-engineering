import json, asyncio
from openai import AsyncOpenAI
from src.tools import registry
from src.schemas import InferenceRequest
from src.tool_runtime import run_tool
from src.inference import BaseClient, OpenAIClient, clients


async def _openai_with_tools(req, tools):
    client = OpenAIClient()
    if client._client is None:
        if not client._api_key:
            raise RuntimeError("OPENAI_API_KEY not set")
        client._client = AsyncOpenAI(api_key=client._api_key)
    messages = list(req.messages)
    while True:
        text, tool_calls, *_ = await client.generate_with_tools(req, tools=tools)
        if not tool_calls:
            return text
        for tc in tool_calls:
            result = run_tool(tc["name"], json.loads(tc["arguments"]))
            messages.append({"role": "tool", "tool_call_id": tc["call_id"], "content": str(result)})
        req.messages = messages


async def run(req):
    client: BaseClient = clients[req.provider]
    return await client.generate(req)


async def agent_demo():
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
    from src.structured_output import repair_parse
    from src.schemas import Person
    obj = await repair_parse(resp.text, Person, clients[req.provider], req, "Extract a person", 2)
    print("parsed:", obj)


if __name__ == "__main__":
    asyncio.run(agent_demo())
