import math
from datetime import datetime
try:
    from .tool_runtime import tool
except ImportError:
    from tool_runtime import tool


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
def search(query: str) -> str:
    """Mock search tool returning a canned result."""
    return f"Top result for '{query}': (placeholder)"
