import json
from typing import Type

from pydantic import BaseModel, Field
from crewai.tools import BaseTool


MOCK_RESULTS = {
    "fine-tuning": "Fine-tuning adapts model weights with task-specific training data.",
    "rag": "RAG retrieves external documents and supplies them to the model at inference time.",
}


class WebSearchInput(BaseModel):
    query: str = Field(description="Search query")


class WebSearchTool(BaseTool):
    name: str = "Mock Web Search"
    description: str = "Search a fixed mock knowledge source for research information."
    args_schema: Type[BaseModel] = WebSearchInput

    def _run(self, query: str) -> str:
        query_lower = query.lower()
        matches = {
            key: value for key, value in MOCK_RESULTS.items() if key in query_lower
        }
        return json.dumps(matches or {"query": query, "result": "No mock result found"})


if __name__ == "__main__":
    print(WebSearchTool().run(query="What is RAG?"))
