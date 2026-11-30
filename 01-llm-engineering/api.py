import json
from fastapi import Depends, FastAPI
from sse_starlette.sse import EventSourceResponse
from agent import get_agent, AgentExecutor
from tool_runtime import registry
from . import tools  # noqa: F401  registers tools

app = FastAPI()


@app.get("/agent")
async def agent(q: str, executor: AgentExecutor=Depends(get_agent)):
    async def gen():
        async for event in executor.stream(q):
            yield {"event": "message", "data": json.dumps(event)}

    return EventSourceResponse(gen())


@app.get("/health")
def health():
    return {'status': 'ok', 'message': 'Agent API is live!'}