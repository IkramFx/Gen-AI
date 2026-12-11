"""Module 20 Exercise 4: Cost attribution system (/analytics/cost & /analytics/cost/daily)."""

import sqlite3
import time
from fastapi import FastAPI
from fastapi.testclient import TestClient

PRICING_PER_1K = {
    "claude-sonnet-4-5": (0.003, 0.015),
    "gpt-4o-mini": (0.00015, 0.0006),
}


class CostTracker:
    def __init__(self, db_path: str = "/tmp/cost_attr.db"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS llm_costs (id INTEGER PRIMARY KEY, session_id TEXT, model TEXT, in_tok INT, out_tok INT, cost_usd REAL, day TEXT, ts REAL)"
        )
        self.conn.commit()

    def record(self, session_id: str, model: str, input_tokens: int, output_tokens: int) -> float:
        in_p, out_p = PRICING_PER_1K.get(model, (0.001, 0.002))
        cost = round((input_tokens / 1000.0) * in_p + (output_tokens / 1000.0) * out_p, 6)
        day = time.strftime("%Y-%m-%d")
        self.conn.execute(
            "INSERT INTO llm_costs (session_id, model, in_tok, out_tok, cost_usd, day, ts) VALUES (?,?,?,?,?,?,?)",
            (session_id, model, input_tokens, output_tokens, cost, day, time.time()),
        )
        self.conn.commit()
        return cost


app = FastAPI()
tracker = CostTracker()


@app.get("/analytics/cost")
def session_cost(session_id: str) -> dict:
    row = tracker.conn.execute(
        "SELECT COALESCE(SUM(cost_usd), 0), COUNT(*) FROM llm_costs WHERE session_id=?",
        (session_id,),
    ).fetchone()
    return {"session_id": session_id, "total_cost_usd": round(row[0], 6), "calls": row[1]}


@app.get("/analytics/cost/daily")
def daily_cost() -> dict:
    rows = tracker.conn.execute(
        "SELECT day, ROUND(SUM(cost_usd), 6) FROM llm_costs GROUP BY day ORDER BY day DESC LIMIT 30"
    ).fetchall()
    return {"daily": [{"date": r[0], "total_cost_usd": r[1]} for r in rows]}


if __name__ == "__main__":
    tracker.record("sess_abc", "claude-sonnet-4-5", 1200, 400)
    tracker.record("sess_abc", "gpt-4o-mini", 800, 200)
    client = TestClient(app)
    print("GET /analytics/cost?session_id=sess_abc:", client.get("/analytics/cost?session_id=sess_abc").json())
    print("GET /analytics/cost/daily:", client.get("/analytics/cost/daily").json())
