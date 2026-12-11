"""Module 17 Exercise 1: HybridMemory combining WindowMemory and VectorMemory."""

import os
import time
import uuid
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "dummy"))


class HybridMemory:
    def __init__(self, session_id: str, max_turns: int = 3, persist_dir: str = "/tmp/hybrid_mem"):
        self.max_turns = max_turns
        self.recent: list[dict] = []
        chroma = chromadb.PersistentClient(path=persist_dir)
        self.col = chroma.get_or_create_collection(f"hybrid_{session_id}", metadata={"hnsw:space": "cosine"})

    def _embed(self, texts: list[str]) -> list[list[float]]:
        resp = client.embeddings.create(model="text-embedding-3-small", input=texts)
        return [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]

    def add(self, role: str, content: str) -> None:
        self.recent.append({"role": role, "content": content})
        if len(self.recent) > self.max_turns * 2:
            self.recent = self.recent[-(self.max_turns * 2) :]
        self.col.add(
            ids=[str(uuid.uuid4())],
            documents=[content],
            embeddings=self._embed([content]),
            metadatas=[{"role": role, "ts": time.time()}],
        )

    def build_context(self, query: str, k_recall: int = 3) -> list[dict]:
        seen = {m["content"] for m in self.recent}
        recalled = []
        if self.col.count() > 0:
            res = self.col.query(
                query_embeddings=self._embed([query]),
                n_results=min(k_recall + len(self.recent), self.col.count()),
                include=["documents", "metadatas"],
            )
            for doc, meta in zip(res["documents"][0], res["metadatas"][0]):
                if doc not in seen:
                    seen.add(doc)
                    recalled.append({"role": meta["role"], "content": f"[Recalled] {doc}"})
                if len(recalled) >= k_recall:
                    break
        return recalled + list(self.recent)


if __name__ == "__main__":
    hm = HybridMemory("demo_user_1", max_turns=2)
    turns = [
        ("user", "My favorite vector DB is ChromaDB for local dev."),
        ("assistant", "ChromaDB is great for local prototyping."),
        ("user", "We deploy our backend on FastAPI with Uvicorn."),
        ("assistant", "FastAPI gives async endpoints and SSE streaming."),
        ("user", "What is chunk overlap?"),
        ("assistant", "10-15% overlap preserves boundary context."),
    ]
    for r, c in turns:
        hm.add(r, c)
    ctx = hm.build_context("Which vector database did I prefer?", k_recall=3)
    print(f"Merged context ({len(ctx)} messages, deduplicated):")
    for m in ctx:
        print(f"  [{m['role']}] {m['content'][:75]}")
