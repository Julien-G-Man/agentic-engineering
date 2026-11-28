import os, json
import inspect, typing
from openai import AsyncOpenAI
from typing import Callable
from pydantic import create_model, BaseModel

registry = {}

def tool(func: Callable):
    sig = inspect.signature(func)
    hints = typing.get_type_hints(func)
    fields = {}
    for name, p in sig.parameters.items():
        t = hints.get(name, str)
        default = p.default if p.default is not inspect.Parameter.empty else ...
        fields[name] = (t, default)
    Model = create_model(func.__name__ + "Args", **fields)
    schema = {
        "type": "function",
        "function": {
            "name": func.__name__,
            "description": (func.__doc__ or "").strip(),
            "parameters": Model.model_json_schema(),
        },
    }
    registry[func.__name__] = (func, Model, schema)
    return func


def run_tool(name, args):
    func, Model, _ = registry[name]
    validated = Model(**args)
    return func(**validated.model_dump())



openai_client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

async def agent_run(req, tools):
    messages = list(req.messages)
    while True:
        resp = await openai_client.chat.completions.create(
            model=req.model, messages=messages, tools=tools
        )
        msg = resp.choices[0].message
        messages.append(msg)
        if not msg.tool_calls:
            return msg.content
        for tc in msg.tool_calls:
            result = run_tool(tc.function.name, json.loads(tc.function.arguments))
            messages.append({"role":"tool","tool_call_id":tc.id,"content":str(result)})