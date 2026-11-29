import os
import json
import asyncio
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


async def run_tool_safe(name, args, timeout=10):
    try:
        return await asyncio.wait_for(asyncio.to_thread(run_tool, name, args), timeout)
    except Exception as e:
        return {"error": str(e), "tool": name}

