from typing import TypedDict

from langgraph.graph import END, START, StateGraph


WEB_RESULTS = {
    "RAG": "RAG combines retrieval and generation for grounded answers.",
    "LoRA": "LoRA adds small trainable rank-decomposition matrices.",
}
NOTES: list[str] = []


class ResearchState(TypedDict):
    topic: str
    findings: str
    summary: str


def web_search(topic: str) -> str:
    return WEB_RESULTS.get(topic, f"No stored result for {topic}; use a live research provider.")


def summarise(text: str) -> str:
    return text[:160]


def save_note(content: str) -> str:
    NOTES.append(content)
    return "saved"


def main() -> None:
    graph = StateGraph(ResearchState)
    graph.add_node("research", lambda state: {
        "findings": web_search(state["topic"]),
        "summary": "",
    })
    graph.add_node("summarise", lambda state: {"summary": summarise(state["findings"])})
    graph.add_node("save", lambda state: {
        "summary": save_note(f"Topic: {state['topic']}\nSummary: {state['summary']}") and state["summary"]
    })
    graph.add_edge(START, "research")
    graph.add_edge("research", "summarise")
    graph.add_edge("summarise", "save")
    graph.add_edge("save", END)
    result = graph.compile().invoke({"topic": "RAG", "findings": "", "summary": ""})
    print(result)
    print("Notes:", NOTES)


if __name__ == "__main__":
    main()
