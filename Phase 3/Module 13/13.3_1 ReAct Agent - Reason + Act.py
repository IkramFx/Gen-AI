import json
import math
import os
import operator
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph


def calculator(expression: str) -> str:
    try:
        allowed = {key: value for key, value in math.__dict__.items() if not key.startswith("_")}
        allowed.update({"abs": abs, "round": round})
        return str(eval(expression, {"__builtins__": {}}, allowed))
    except Exception as error:
        return f"Error: {error}"


def token_cost_lookup(model: str) -> str:
    costs = {
        "gpt-4o": {"input": 2.50, "output": 10.00},
        "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        "claude-sonnet-4-5": {"input": 3.00, "output": 15.00},
    }
    if model not in costs:
        return json.dumps({"model": model, "error": "Unknown model"})
    return json.dumps({"model": model, "input_per_1M": costs[model]["input"], "output_per_1M": costs[model]["output"]})


TOOLS = {"calculator": calculator, "token_cost_lookup": token_cost_lookup}
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a safe mathematical expression.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "token_cost_lookup",
            "description": "Look up LLM token pricing.",
            "parameters": {
                "type": "object",
                "properties": {"model": {"type": "string"}},
                "required": ["model"],
            },
        },
    },
]


class ReActState(TypedDict):
    messages: Annotated[list, operator.add]


def main() -> None:
    load_dotenv()
    llm = ChatOpenAI(model="gpt-4o", api_key=os.environ["OPENAI_API_KEY"]).bind_tools(TOOL_SCHEMAS)
    system = SystemMessage(content="Use tools when calculations or pricing lookups are needed.")

    def agent_node(state: ReActState) -> dict:
        return {"messages": [llm.invoke([system] + state["messages"])]}

    def tool_node(state: ReActState) -> dict:
        last_message = state["messages"][-1]
        tool_messages = []
        for tool_call in getattr(last_message, "tool_calls", []):
            output = TOOLS[tool_call["name"]](**tool_call["args"])
            tool_messages.append(ToolMessage(content=output, tool_call_id=tool_call["id"]))
        return {"messages": tool_messages}

    def should_use_tools(state: ReActState) -> str:
        last_message = state["messages"][-1]
        return "tools" if getattr(last_message, "tool_calls", None) else END

    graph = StateGraph(ReActState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_use_tools, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    agent = graph.compile()
    question = (
        "A pipeline processes 10000 requests per day. Each uses 800 input and 300 output tokens "
        "with gpt-4o. What is the daily cost in USD?"
    )
    result = agent.invoke({"messages": [HumanMessage(content=question)]})
    for message in result["messages"]:
        if isinstance(message, AIMessage) and not getattr(message, "tool_calls", None):
            print("Final answer:", message.content)


if __name__ == "__main__":
    main()
