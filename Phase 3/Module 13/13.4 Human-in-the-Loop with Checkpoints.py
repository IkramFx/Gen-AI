import operator
from typing import Annotated, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph


class ReviewState(TypedDict):
    plan: str
    approved: bool
    result: str
    messages: Annotated[list[str], operator.add]


def plan_node(state: ReviewState) -> dict:
    plan = "Step 1: Query vector DB. Step 2: Summarise results. Step 3: Format response."
    return {"plan": plan, "messages": [f"Plan created: {plan}"]}


def execute_node(state: ReviewState) -> dict:
    if not state["approved"]:
        return {"result": "Execution skipped - plan not approved.", "messages": ["Skipped."]}
    return {"result": "Pipeline executed successfully.", "messages": ["Executed."]}


def main() -> None:
    graph = StateGraph(ReviewState)
    graph.add_node("plan", plan_node)
    graph.add_node("execute", execute_node)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "execute")
    graph.add_edge("execute", END)
    app = graph.compile(checkpointer=MemorySaver(), interrupt_before=["execute"])
    config = {"configurable": {"thread_id": "review-session-1"}}
    state = app.invoke({"plan": "", "approved": False, "result": "", "messages": []}, config=config)
    print("Plan:", state["plan"])
    print("Waiting for human approval...")
    state["approved"] = True
    final_state = app.invoke(state, config=config)
    print("Result:", final_state["result"])


if __name__ == "__main__":
    main()
