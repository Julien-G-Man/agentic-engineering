"""What happens to a node that pauses for a human?"""

from typing import TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class State(TypedDict, total=False):
    fix: str
    decision: str


def write_fix(state: State) -> dict:
    print("  write_fix: running")
    return {"fix": "return a + b"}


def ask_human(state: State) -> dict:
    print("  ask_human: BEFORE the pause")
    decision = interrupt({"question": "Apply this fix?", "fix": state["fix"]})
    print("  ask_human: AFTER the pause")
    return {"decision": decision}


builder = StateGraph(State)
builder.add_node(write_fix)
builder.add_node(ask_human)
builder.add_edge(START, "write_fix")
builder.add_edge("write_fix", "ask_human")
builder.add_edge("ask_human", END)
graph = builder.compile(checkpointer=InMemorySaver())

config = {"configurable": {"thread_id": "incident-1"}}

print("1. Start")
paused = graph.invoke({}, config)
print("  paused with:", paused["__interrupt__"][0].value)
print("  waiting at:", graph.get_state(config).next)

answer = input("2. Your decision (approve/reject): ")

print("3. Resume")
print("  final state:", graph.invoke(Command(resume=answer), config))
