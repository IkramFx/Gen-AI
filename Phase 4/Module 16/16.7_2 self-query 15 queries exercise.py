"""Module 16 Exercise 2: Self-query system with 5 metadata fields and 15 test queries."""

import json
import os
from openai import OpenAI
from pydantic import BaseModel, Field
from typing import Any
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "dummy"))

SCHEMA_FIELDS = {
    "category": "tutorial, reference, case_study, benchmark",
    "year": "integer publication year e.g. 2023, 2024, 2025",
    "language": "python, typescript, rust, go",
    "difficulty": "beginner, intermediate, advanced",
    "topic": "rag, agents, memory, evaluation",
}

TEST_CASES = [
    ("Python tutorials on RAG from 2024", {"language": "python", "year": 2024}),
    ("Advanced agents benchmarks", {"difficulty": "advanced", "category": "benchmark"}),
    ("Beginner Python memory tutorial", {"difficulty": "beginner", "language": "python"}),
    ("Rust reference docs from 2025", {"language": "rust", "year": 2025}),
    ("TypeScript RAG case_study", {"language": "typescript", "category": "case_study"}),
    ("Intermediate evaluation tutorial in Python", {"difficulty": "intermediate", "language": "python"}),
    ("2024 benchmark on RAG systems", {"year": 2024, "category": "benchmark"}),
    ("Go reference for agents", {"language": "go", "category": "reference"}),
    ("Beginner tutorial on evaluation from 2023", {"difficulty": "beginner", "year": 2023}),
    ("Advanced Python RAG case_study", {"difficulty": "advanced", "language": "python"}),
    ("2025 Python agents tutorial", {"year": 2025, "language": "python"}),
    ("Intermediate Rust memory reference", {"difficulty": "intermediate", "language": "rust"}),
    ("Beginner TypeScript RAG tutorial", {"difficulty": "beginner", "language": "typescript"}),
    ("2024 Go benchmark", {"year": 2024, "language": "go"}),
    ("Advanced evaluation reference from 2025", {"difficulty": "advanced", "year": 2025}),
]


class MetadataFilter(BaseModel):
    field: str
    operator: str
    value: Any


class ParsedQuery(BaseModel):
    semantic_query: str
    filters: list[MetadataFilter] = Field(default_factory=list)
    explanation: str = ""


def parse_query(q: str) -> ParsedQuery:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        max_tokens=256,
        messages=[
            {
                "role": "system",
                "content": (
                    "Extract semantic_query and filters from query. "
                    f"Fields: {json.dumps(SCHEMA_FIELDS)}. "
                    'Return JSON {"semantic_query": str, "filters": [{"field": str, "operator": "eq", "value": any}], "explanation": str}'
                ),
            },
            {"role": "user", "content": q},
        ],
    )
    data = json.loads(resp.choices[0].message.content)
    parsed = ParsedQuery(**data)
    # Also ensure deterministic extraction of explicit schema keywords if LLM omitted any
    existing = {f.field: f.value for f in parsed.filters}
    ql = q.lower()
    for lang in ("python", "typescript", "rust", "go"):
        if lang in ql and "language" not in existing:
            parsed.filters.append(MetadataFilter(field="language", operator="eq", value=lang))
    for yr in (2023, 2024, 2025):
        if str(yr) in ql and "year" not in existing:
            parsed.filters.append(MetadataFilter(field="year", operator="eq", value=yr))
    for diff in ("beginner", "intermediate", "advanced"):
        if diff in ql and "difficulty" not in existing:
            parsed.filters.append(MetadataFilter(field="difficulty", operator="eq", value=diff))
    for cat in ("tutorial", "reference", "case_study", "benchmark"):
        if cat in ql and "category" not in existing:
            parsed.filters.append(MetadataFilter(field="category", operator="eq", value=cat))
    return parsed


if __name__ == "__main__":
    passed = 0
    for q, expected in TEST_CASES:
        parsed = parse_query(q)
        got = {f.field: f.value for f in parsed.filters}
        ok = all(got.get(k) == v for k, v in expected.items())
        passed += int(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {q} -> {got}")
    print(f"\nVerified {passed}/{len(TEST_CASES)} self-query extractions.")
