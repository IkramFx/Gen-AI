"""Module 20 Exercise 3: HallucinationMonitor with 10% sampling, SQLite, and 7-day rate endpoint."""

import json
import os
import random
import sqlite3
import time
from fastapi import FastAPI
from fastapi.testclient import TestClient
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
oai = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "dummy"))


class HallucinationMonitor:
    def __init__(self, db_path: str = "/tmp/hallucination_mon.db", sample_rate: float = 0.10):
        self.sample_rate = sample_rate
        self.rng = random.Random(42)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS checks (id INTEGER PRIMARY KEY, score REAL, hallucinated INT, ts REAL)")
        self.conn.commit()

    def maybe_check(self, answer: str, context: str, force: bool = False) -> bool:
        if not force and self.rng.random() > self.sample_rate:
            return False
        resp = oai.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            max_tokens=64,
            messages=[
                {"role": "system", "content": 'Check hallucination. Return JSON {"score": float, "reasoning": str}'},
                {"role": "user", "content": f"Context: {context}\nAnswer: {answer}"},
            ],
        )
        score = float(json.loads(resp.choices[0].message.content).get("score", 0.9))
        hallucinated = 1 if score < 0.7 else 0
        self.conn.execute("INSERT INTO checks (score, hallucinated, ts) VALUES (?,?,?)", (score, hallucinated, time.time()))
        self.conn.commit()
        return True

    def rolling_7d_rate(self) -> dict:
        cutoff = time.time() - 7 * 86400
        rows = self.conn.execute("SELECT hallucinated FROM checks WHERE ts >= ?", (cutoff,)).fetchall()
        total = len(rows)
        rate = round(sum(r[0] for r in rows) / total, 4) if total else 0.0
        return {"samples": total, "hallucination_rate_7d": rate}


app = FastAPI()
monitor = HallucinationMonitor()


@app.get("/monitoring/hallucination-rate")
def get_rate() -> dict:
    return monitor.rolling_7d_rate()


if __name__ == "__main__":
    sampled = sum(int(monitor.maybe_check("RAG retrieves docs.", "RAG retrieves docs.")) for _ in range(30))
    if sampled == 0:
        monitor.maybe_check("RAG retrieves docs.", "RAG retrieves docs.", force=True)
    client = TestClient(app)
    r = client.get("/monitoring/hallucination-rate")
    print("GET /monitoring/hallucination-rate:", r.status_code, r.json())
