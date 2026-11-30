import json
from fastapi import FastAPI
from sse_starlette.sse import EventSourceResponse

from src.agent import get_agent
from src.schemas import AgentRequest
from . import tools  # noqa: F401  registers tools

app = FastAPI()


@app.post("/agent")
async def agent(req: AgentRequest):
    agent = get_agent(req.provider, req.model, req.use_tools)

    async def gen():
        async for event in agent.stream(req.query, use_tools=req.use_tools):
            yield {"event": "message", "data": json.dumps(event)}

    return EventSourceResponse(gen())


@app.get("/health")
def health():
    return {"status": "ok", "message": "Agent API is live!"}
