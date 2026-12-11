import operator
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph


class AgentState(TypedDict):
    messages: Annotated[list[str], operator.add]
    step_count: int
    final_answer: str


def think_node(state: AgentState) -> dict:
    return {
        "messages": [f"Step {state['step_count'] + 1}: analysing the problem..."],
        "step_count": state["step_count"] + 1,
    }


def answer_node(state: AgentState) -> dict:
    return {"final_answer": "Based on my analysis, the answer is X."}


def should_continue(state: AgentState) -> str:
    return "think" if state["step_count"] < 2 else "answer"


def main() -> None:
    graph = StateGraph(AgentState)
    graph.add_node("think", think_node)
    graph.add_node("answer", answer_node)
    graph.add_edge(START, "think")
    graph.add_conditional_edges("think", should_continue, {"think": "think", "answer": "answer"})
    graph.add_edge("answer", END)
    result = graph.compile().invoke({
        "messages": [],
        "step_count": 0,
        "final_answer": "",
    })
    print("Messages:", result["messages"])
    print("Answer:", result["final_answer"])


if __name__ == "__main__":
    main()
