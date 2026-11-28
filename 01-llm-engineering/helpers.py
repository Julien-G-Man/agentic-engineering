import tiktoken
from pydantic import BaseModel


def count_tokens(messages: list[dict], model="gpt-4o-mini"):
    enc = tiktoken.encoding_for_model(model)
    total = 0
    for m in messages:
        total += 4
        total += len(enc.encode(m.get("content", "")))
        total += len(enc.encode(m.get("role", "")))
    return total + 2


def trim_context(messages, max_tokens, model="gpt-4o-mini"):
    system = [m for m in messages if m["role"] == "system"]
    others = [m for m in messages if m["role"] != "system"]
    while others and count_tokens(system + others, model) > max_tokens:
        others.pop(0)
    return system + others
