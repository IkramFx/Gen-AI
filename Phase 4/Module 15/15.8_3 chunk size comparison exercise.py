"""Module 15 Exercise 3: Compare chunk sizes (256, 512, 1024) using Precision@3."""

import os
import numpy as np
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "dummy"))

CORPUS = {
    "doc_rag": (
        "Retrieval-Augmented Generation (RAG) combines a retriever and a generator. "
        "Offline indexing chunks documents, embeds them, and stores them in a vector database. "
        "Online retrieval embeds the user query and fetches the top-k most relevant chunks."
    ) * 3,
    "doc_chunking": (
        "Chunking is the most impactful decision in RAG pipelines. "
        "Fixed-size character chunking is fast, while recursive splitting respects paragraph and sentence boundaries. "
        "An overlap of 10 to 15 percent prevents losing context at chunk borders."
    ) * 3,
    "doc_rerank": (
        "First-pass embedding retrieval is fast but approximate. "
        "Reranking uses a cross-encoder or LLM-as-judge to score candidate chunks accurately. "
        "Typically you fetch top-20 candidates and rerank down to the top-3."
    ) * 3,
    "doc_memory": (
        "LLMs are stateless between API calls. Window memory retains the last N conversation turns. "
        "Summary memory compresses older turns to save tokens, while SQLite PersistentSession stores history across restarts."
    ) * 3,
    "doc_eval": (
        "RAG evaluation measures context precision, context recall, faithfulness, and answer relevance. "
        "Faithfulness checks whether every claim in the answer is supported by the retrieved context without hallucination."
    ) * 3,
}

TEST_PAIRS = [
    ("What are the stages of RAG?", "doc_rag"),
    ("How does offline indexing work in RAG?", "doc_rag"),
    ("What overlap percentage is recommended for chunking?", "doc_chunking"),
    ("Why use recursive splitting over fixed-size?", "doc_chunking"),
    ("Why do we rerank after embedding retrieval?", "doc_rerank"),
    ("How many candidates are usually fetched before reranking?", "doc_rerank"),
    ("How does window memory work?", "doc_memory"),
    ("How do you persist chat history across restarts?", "doc_memory"),
    ("What does faithfulness measure in RAG?", "doc_eval"),
    ("Name the four key RAG evaluation metrics.", "doc_eval"),
]


def chunk_text(text: str, size: int) -> list[str]:
    overlap = max(20, int(size * 0.12))
    chunks, start = [], 0
    while start < len(text):
        chunks.append(text[start : min(start + size, len(text))])
        start += size - overlap
    return chunks


def embed(texts: list[str]) -> np.ndarray:
    resp = client.embeddings.create(model="text-embedding-3-small", input=texts)
    vecs = np.array([e.embedding for e in sorted(resp.data, key=lambda x: x.index)], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    return vecs / np.where(norms == 0, 1.0, norms)


def eval_chunk_size(size: int) -> float:
    all_chunks, owners = [], []
    for doc_id, text in CORPUS.items():
        for c in chunk_text(text, size):
            all_chunks.append(c)
            owners.append(doc_id)

    doc_matrix = embed(all_chunks)
    q_matrix = embed([q for q, _ in TEST_PAIRS])

    precisions = []
    for i, (_, expected_doc) in enumerate(TEST_PAIRS):
        sims = doc_matrix @ q_matrix[i]
        top3_idx = np.argsort(sims)[::-1][:3]
        hits = sum(1 for idx in top3_idx if owners[int(idx)] == expected_doc)
        precisions.append(hits / 3.0)
    return sum(precisions) / len(precisions)


if __name__ == "__main__":
    print(f"{'Chunk Size':<12} {'Precision@3':>12}")
    print("-" * 26)
    for size in (256, 512, 1024):
        p3 = eval_chunk_size(size)
        print(f"{size:<12} {p3:>12.3f}")
