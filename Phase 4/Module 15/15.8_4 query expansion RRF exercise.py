"""Module 15 Exercise 4: Query expansion with 3 paraphrases + Reciprocal Rank Fusion."""

import json
import os
from collections import defaultdict
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "dummy"))

DOCS = [
    ("d1", "Recursive character splitting preserves paragraph and sentence boundaries during chunking."),
    ("d2", "HyDE generates a hypothetical answer passage before embedding to bridge short queries and long docs."),
    ("d3", "Reciprocal Rank Fusion merges multiple ranked lists using 1 / (k + rank) without score normalization."),
    ("d4", "Reranking uses an LLM or cross-encoder to re-score the top-20 first-pass retrieval candidates."),
    ("d5", "Chunk overlap of 10-15% prevents losing context when a sentence spans two chunks."),
]


def expand_query(query: str) -> list[str]:
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        max_tokens=200,
        messages=[
            {"role": "system", "content": 'Return JSON {"paraphrases": ["q1", "q2", "q3"]} with 3 distinct paraphrases.'},
            {"role": "user", "content": query},
        ],
    )
    try:
        data = json.loads(resp.choices[0].message.content)
        paras = data.get("paraphrases", [])[:3]
    except Exception:
        paras = []
    if len(paras) < 3:
        paras = [
            f"How does {query.lower()} work?",
            f"Explain {query.lower()} in RAG systems",
            f"Best practices for {query.lower()}",
        ]
    return [query] + paras[:3]


def embed(texts: list[str]) -> np.ndarray:
    resp = client.embeddings.create(model="text-embedding-3-small", input=texts)
    vecs = np.array([e.embedding for e in sorted(resp.data, key=lambda x: x.index)], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1.0, norms)


if __name__ == "__main__":
    query = "merging multiple search result lists"
    queries = expand_query(query)
    print("Expanded queries:")
    for i, q in enumerate(queries):
        print(f"  {i + 1}. {q}")

    doc_mat = embed([t for _, t in DOCS])
    q_mat = embed(queries)

    rrf = defaultdict(float)
    for qi in range(len(queries)):
        sims = doc_mat @ q_mat[qi]
        ranked = np.argsort(sims)[::-1]
        for rank, idx in enumerate(ranked, start=1):
            doc_id = DOCS[int(idx)][0]
            rrf[doc_id] += 1.0 / (60 + rank)

    lookup = dict(DOCS)
    print("\nRRF Merged Results:")
    for doc_id, score in sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:3]:
        print(f"  [{score:.5f}] {doc_id}: {lookup[doc_id]}")
