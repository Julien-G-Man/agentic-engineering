import os
import math
from datetime import datetime
from openai import OpenAI

from .tool_runtime import tool


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic math expression."""
    try:
        return str(eval(expression, {"__builtins__": {}}, {"sqrt": math.sqrt, "pi": math.pi}))
    except Exception as e:
        return f"error: {e}"


@tool
def current_time() -> str:
    """Return the current UTC time."""
    return datetime.utcnow().isoformat() + "Z"


@tool
def web_search(query: str) -> str:
    """Search the web using OpenAI's native web search tool."""
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    resp = client.responses.create(
        model="gpt-4o-mini",
        input=query,
        tools=[{"type": "web_search_preview"}],
    )
    return resp.output_text
