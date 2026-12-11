"""Module 19 Exercise 2: ConversationStore backed by SQLite + GET /v1/sessions/{session_id}."""

import sqlite3
import time
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient


class ConversationStore:
    def __init__(self, db_path: str = "/tmp/m19_sessions.db"):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS sessions (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT, role TEXT, content TEXT, ts REAL)"
        )
        self.conn.commit()

    def append(self, session_id: str, role: str, content: str) -> None:
        self.conn.execute(
            "INSERT INTO sessions (session_id, role, content, ts) VALUES (?,?,?,?)",
            (session_id, role, content, time.time()),
        )
        self.conn.commit()

    def get_history(self, session_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT role, content, ts FROM sessions WHERE session_id=? ORDER BY id ASC",
            (session_id,),
        ).fetchall()
        return [{"role": r[0], "content": r[1], "ts": r[2]} for r in rows]


app = FastAPI()
store = ConversationStore()


@app.get("/v1/sessions/{session_id}")
def get_session(session_id: str) -> dict:
    history = store.get_history(session_id)
    if not history:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"session_id": session_id, "messages": history}


if __name__ == "__main__":
    store.append("sess_42", "user", "What is FastAPI?")
    store.append("sess_42", "assistant", "FastAPI is an async Python web framework.")
    client = TestClient(app)
    r = client.get("/v1/sessions/sess_42")
    print("GET /v1/sessions/sess_42:", r.status_code, r.json())
