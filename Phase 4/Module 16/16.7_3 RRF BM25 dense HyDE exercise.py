"""Module 16 Exercise 3: RRF merging BM25, Dense, and HyDE vs individual Precision@3."""

import os
import re
from collections import defaultdict
import numpy as np
from rank_bm25 import BM25Okapi
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
oai = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "dummy"))

DOCS = [
    ("d1", "BM25 uses term frequency and inverse document frequency for sparse keyword retrieval."),
    ("d2", "Dense vector embeddings capture semantic similarity using cosine distance in ChromaDB."),
    ("d3", "HyDE generates a hypothetical document passage before embedding to match document style."),
    ("d4", "Reciprocal Rank Fusion blends multiple ranked retrieval lists without score normalization."),
    ("d5", "Recursive character splitting keeps paragraphs and sentences intact during chunking."),
]

EVAL_SET = [
    ("sparse keyword TF-IDF retrieval", "d1"),
    ("semantic similarity vector search", "d2"),
    ("hypothetical passage embedding", "d3"),
    ("merge ranked lists without normalizing", "d4"),
    ("preserve sentence boundaries when chunking", "d5"),
]


def tokenize(t: str) -> list[str]:
    return re.findall(r"\w+", t.lower())


def embed(texts: list[str]) -> np.ndarray:
    resp = oai.embeddings.create(model="text-embedding-3-small", input=texts)
    vecs = np.array([e.embedding for e in sorted(resp.data, key=lambda x: x.index)], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1.0, norms)


def rrf_merge(lists: list[list[str]], k: int = 60, top_n: int = 3) -> list[str]:
    scores = defaultdict(float)
    for lst in lists:
        for rank, doc_id in enumerate(lst, start=1):
            scores[doc_id] += 1.0 / (k + rank)
    return [d for d, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_n]]


if __name__ == "__main__":
    ids = [d[0] for d in DOCS]
    bm25 = BM25Okapi([tokenize(d[1]) for d in DOCS])
    doc_mat = embed([d[1] for d in DOCS])

    totals = {"BM25": 0.0, "Dense": 0.0, "HyDE": 0.0, "RRF": 0.0}
    for query, target in EVAL_SET:
        bm25_scores = bm25.get_scores(tokenize(query))
        bm25_rank = [ids[int(i)] for i in np.argsort(bm25_scores)[::-1]]

        q_vec = embed([query])[0]
        dense_rank = [ids[int(i)] for i in np.argsort(doc_mat @ q_vec)[::-1]]

        hyp_vec = embed([f"In RAG systems, {query} is handled by dedicated retrieval pipelines."])[0]
        hyde_rank = [ids[int(i)] for i in np.argsort(doc_mat @ hyp_vec)[::-1]]

        rrf_top3 = rrf_merge([bm25_rank, dense_rank, hyde_rank], k=60, top_n=3)

        totals["BM25"] += 1.0 / 3.0 if target in bm25_rank[:3] else 0.0
        totals["Dense"] += 1.0 / 3.0 if target in dense_rank[:3] else 0.0
        totals["HyDE"] += 1.0 / 3.0 if target in hyde_rank[:3] else 0.0
        totals["RRF"] += 1.0 / 3.0 if target in rrf_top3 else 0.0

    print("Method Precision@3 Comparison:")
    for name, val in totals.items():
        print(f"  {name:<8}: {val / len(EVAL_SET):.3f}")
