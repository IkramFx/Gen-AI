from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from typing import List

import os

from dotenv import load_dotenv
load_dotenv()
llm = ChatOpenAI(model="SenseNova 6.8 Flash-Lite", api_key=os.environ["OPENAI_API_KEY"])

# Pydantic schema for structured output
class ModelComparison(BaseModel):
    models: List[str] = Field(description="Model names compared")
    best_for_cost: str = Field(description="Most cost-effective model")
    best_for_quality: str = Field(description="Highest quality model")
    recommendation: str = Field(description="Overall recommendation")

# Use with_structured_output for schema-enforced responses (OpenAI)
structured_llm = llm.with_structured_output(ModelComparison)
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an AI model comparison expert."),
    ("human", "Compare these models for a startup on a budget:\n{models}"),
    ])

chain = prompt | structured_llm
result: ModelComparison = chain.invoke({
    "models": "SenseNova 6.8 Flash-Lite, Qwen3 Omni Flash (Free), Qwen3.8 Max (Free)"
    })

print(f"Best for cost:{result.best_for_cost}")
print(f"Best for quality:{result.best_for_quality}")
print(f"Recommendation:{result.recommendation}")