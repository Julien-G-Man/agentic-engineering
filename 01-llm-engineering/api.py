import json
from fastapi import FastAPI
from sse_starlette.sse import EventSourceResponse
from .agent import react_stream

app = FastAPI()


@app.get("/agent")
async def agent(q: str, provider: str = "ollama", model: str = "llama3.2"):
    async def gen():
        async for event in react_stream(q, provider=provider, model=model):
            yield {"event": "message", "data": json.dumps(event)}

    return EventSourceResponse(gen())
