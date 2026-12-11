"""Module 17 Exercise 3: PersistentSession.search_history using Python cosine similarity."""

import math
import os
import sqlite3
import time
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
oai = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "dummy"))


def cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


class SearchablePersistentSession:
    def __init__(self, db_path: str, session_id: str):
        self.session_id = session_id
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, ts REAL)"
        )
        self.conn.commit()

    def add_message(self, role: str, content: str) -> None:
        self.conn.execute(
            "INSERT INTO messages (session_id, role, content, ts) VALUES (?,?,?,?)",
            (self.session_id, role, content, time.time()),
        )
        self.conn.commit()

    def search_history(self, query: str, top_k: int = 3) -> list[dict]:
        rows = self.conn.execute(
            "SELECT role, content, ts FROM messages WHERE session_id=?", (self.session_id,)
        ).fetchall()
        if not rows:
            return []
        texts = [query] + [r[1] for r in rows]
        resp = oai.embeddings.create(model="text-embedding-3-small", input=texts)
        vecs = [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]
        q_vec, msg_vecs = vecs[0], vecs[1:]
        scored = [
            {"role": r[0], "content": r[1], "score": round(cosine_sim(q_vec, v), 4)}
            for r, v in zip(rows, msg_vecs)
        ]
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def close(self):
        self.conn.close()


if __name__ == "__main__":
    s = SearchablePersistentSession("/tmp/m17_search.db", "alice_01")
    for r, c in [
        ("user", "How do I tune chunk size in RAG?"),
        ("assistant", "Use 256-512 tokens with 10-15% overlap."),
        ("user", "What database should I use for session memory?"),
        ("assistant", "SQLite works well for single-server persistence."),
    ]:
        s.add_message(r, c)
    hits = s.search_history("SQLite persistence for memory", top_k=2)
    print("Search history top-2 hits:")
    for h in hits:
        print(f"  [{h['score']:.4f}] ({h['role']}) {h['content']}")
    s.close()
