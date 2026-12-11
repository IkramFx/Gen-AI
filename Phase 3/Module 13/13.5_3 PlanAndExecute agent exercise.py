import operator
import os
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph


class PlanState(TypedDict):
    task: str
    plan: list[str]
    current_step: int
    results: Annotated[list[str], operator.add]


def main() -> None:
    load_dotenv()
    llm = ChatOpenAI(model="gpt-4o", api_key=os.environ["OPENAI_API_KEY"])
    planner_prompt = ChatPromptTemplate.from_messages([
        ("system", "Create a numbered list of 3 concise execution steps."),
        ("human", "{task}"),
    ])
    planner = planner_prompt | llm | StrOutputParser()

    def plan_node(state: PlanState) -> dict:
        lines = planner.invoke({"task": state["task"]}).splitlines()
        steps = [line.strip() for line in lines if line.strip()]
        return {"plan": steps, "current_step": 0}

    def execute_node(state: PlanState) -> dict:
        if state["current_step"] >= len(state["plan"]):
            return {}
        step = state["plan"][state["current_step"]]
        return {
            "results": [f"Executed: {step}"],
            "current_step": state["current_step"] + 1,
        }

    def should_continue(state: PlanState) -> str:
        return "execute" if state["current_step"] < len(state["plan"]) else END

    graph = StateGraph(PlanState)
    graph.add_node("plan", plan_node)
    graph.add_node("execute", execute_node)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "execute")
    graph.add_conditional_edges("execute", should_continue, {"execute": "execute", END: END})
    print(graph.compile().invoke({"task": "Research a topic and produce a report", "plan": [], "current_step": 0, "results": []}))


if __name__ == "__main__":
    main()
