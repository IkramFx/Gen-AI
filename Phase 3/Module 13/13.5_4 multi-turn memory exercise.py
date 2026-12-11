import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph


class MemoryState(TypedDict):
    messages: Annotated[list[str], operator.add]


def remember(state: MemoryState) -> dict:
    return {"messages": [f"Remembered: {state['messages'][-1]}"]}


def main() -> None:
    graph = StateGraph(MemoryState)
    graph.add_node("remember", remember)
    graph.add_edge(START, "remember")
    graph.add_edge("remember", END)
    app = graph.compile(checkpointer=MemorySaver())
    config = {"configurable": {"thread_id": "fixed-thread-id"}}
    first = app.invoke({"messages": ["My name is Budi"]}, config=config)
    second = app.invoke({"messages": ["What is my name?"]}, config=config)
    print("First:", first["messages"])
    print("Second:", second["messages"])


if __name__ == "__main__":
    main()
