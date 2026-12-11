"""Module 16 Exercise 1: Compare Precision@3 with and without HyDE on 10 test queries."""

import os
import numpy as np
from openai import OpenAI
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()
oai = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "dummy"))
ant = Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", "dummy"))

CORPUS = [
    ("d1", "Chunking splits large documents into overlapping 256-512 token segments so embeddings stay focused."),
    ("d2", "HyDE asks an LLM to write a hypothetical answer passage and embeds that passage for retrieval."),
    ("d3", "Reciprocal Rank Fusion combines multiple ranked lists using 1 / (k + rank) with k=60."),
    ("d4", "BM25 is a sparse lexical retrieval algorithm using term frequency and inverse document frequency."),
    ("d5", "Hybrid search blends BM25 keyword scores with dense cosine similarity using a weight alpha."),
    ("d6", "LLM-as-judge reranking scores top-20 first-pass candidates on a 0-10 scale to pick the best 3."),
    ("d7", "Window memory retains the last N turn pairs and drops older messages to cap prompt length."),
    ("d8", "Summary memory compresses older conversation turns into a running summary paragraph."),
    ("d9", "Entity memory extracts structured facts about people, organizations, and products into a store."),
    ("d10", "PersistentSession stores messages, entities, and summaries in SQLite across process restarts."),
]

QUERIES = [
    ("How to split long docs?", "d1"),
    ("Hypothetical document embedding?", "d2"),
    ("Merge ranked lists without normalizing?", "d3"),
    ("Keyword TF-IDF search?", "d4"),
    ("Combine sparse and dense search?", "d5"),
    ("Re-score top 20 candidates?", "d6"),
    ("Keep last N turns?", "d7"),
    ("Compress old chat history?", "d8"),
    ("Track facts about people?", "d9"),
    ("Save chat state in SQLite?", "d10"),
]


def embed(texts: list[str]) -> np.ndarray:
    resp = oai.embeddings.create(model="text-embedding-3-small", input=texts)
    vecs = np.array([e.embedding for e in sorted(resp.data, key=lambda x: x.index)], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1.0, norms)


def make_hypothesis(query: str) -> str:
    try:
        resp = ant.messages.create(
            model="claude-sonnet-4-5",
            max_tokens=120,
            system="Write a short 2-sentence factual passage that directly answers the question.",
            messages=[{"role": "user", "content": query}],
        )
        return resp.content[0].text.strip()
    except Exception:
        return f"Technical explanation for {query}: uses standard RAG and memory engineering patterns."


if __name__ == "__main__":
    doc_ids = [d[0] for d in CORPUS]
    doc_mat = embed([d[1] for d in CORPUS])

    direct_p3, hyde_p3 = [], []
    for q, expected in QUERIES:
        q_vec = embed([q])[0]
        hyp_vec = embed([make_hypothesis(q)])[0]

        top_direct = [doc_ids[int(i)] for i in np.argsort(doc_mat @ q_vec)[::-1][:3]]
        top_hyde = [doc_ids[int(i)] for i in np.argsort(doc_mat @ hyp_vec)[::-1][:3]]

        direct_p3.append(1.0 / 3.0 if expected in top_direct else 0.0)
        hyde_p3.append(1.0 / 3.0 if expected in top_hyde else 0.0)

    print(f"Direct Retrieval Mean Precision@3 : {sum(direct_p3)/len(direct_p3):.3f}")
    print(f"HyDE Retrieval   Mean Precision@3 : {sum(hyde_p3)/len(hyde_p3):.3f}")
