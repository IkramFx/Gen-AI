import json
from typing import Type

from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class TokenCostCalculatorInput(BaseModel):
    model: str = Field(description="LLM model name")
    input_tokens: int = Field(description="Number of input tokens")
    output_tokens: int = Field(description="Number of output tokens")


class TokenCostCalculator(BaseTool):
    name: str = "Token Cost Calculator"
    description: str = "Calculate the USD cost of an LLM API call."
    args_schema: Type[BaseModel] = TokenCostCalculatorInput

    def _run(self, model: str, input_tokens: int, output_tokens: int) -> str:
        pricing = {
            "gpt-4o": {"input": 2.50, "output": 10.00},
            "gpt-4o-mini": {"input": 0.15, "output": 0.60},
        }
        if model not in pricing:
            return json.dumps({"error": "Unknown model"})
        price = pricing[model]
        cost = (input_tokens * price["input"] + output_tokens * price["output"]) / 1_000_000
        return json.dumps({"model": model, "cost_usd": round(cost, 6)})


class ModelContextLookupInput(BaseModel):
    model: str = Field(description="LLM model name")


class ModelContextLookup(BaseTool):
    name: str = "Model Context Window Lookup"
    description: str = "Look up the context window size of an LLM."
    args_schema: Type[BaseModel] = ModelContextLookupInput

    def _run(self, model: str) -> str:
        windows = {
            "gpt-4o": 128_000,
            "gpt-4o-mini": 128_000,
            "claude-sonnet-4-5": 200_000,
        }
        return json.dumps({"model": model, "context_window_tokens": windows.get(model, "Unknown")})


if __name__ == "__main__":
    print(TokenCostCalculator().run(model="gpt-4o", input_tokens=1000, output_tokens=500))
    print(ModelContextLookup().run(model="gpt-4o"))
