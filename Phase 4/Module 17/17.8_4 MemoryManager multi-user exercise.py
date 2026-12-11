"""Module 17 Exercise 4: Multi-user MemoryManager with max history enforcement & JSON export."""

import json
import sqlite3
import time


class MemoryManager:
    def __init__(self, db_path: str = "/tmp/m17_manager.db", max_messages_per_user: int = 4):
        self.max_messages = max_messages_per_user
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS user_messages (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT, role TEXT, content TEXT, ts REAL)"
        )
        self.conn.commit()

    def add_message(self, user_id: str, role: str, content: str) -> None:
        self.conn.execute(
            "INSERT INTO user_messages (user_id, role, content, ts) VALUES (?,?,?,?)",
            (user_id, role, content, time.time()),
        )
        # Enforce max history size by deleting oldest messages when exceeded
        rows = self.conn.execute(
            "SELECT id FROM user_messages WHERE user_id=? ORDER BY id DESC", (user_id,)
        ).fetchall()
        if len(rows) > self.max_messages:
            to_delete = [(r[0],) for r in rows[self.max_messages :]]
            self.conn.executemany("DELETE FROM user_messages WHERE id=?", to_delete)
        self.conn.commit()

    def export_session(self, user_id: str) -> str:
        rows = self.conn.execute(
            "SELECT role, content, ts FROM user_messages WHERE user_id=? ORDER BY id ASC", (user_id,)
        ).fetchall()
        payload = {"user_id": user_id, "messages": [{"role": r[0], "content": r[1], "ts": r[2]} for r in rows]}
        return json.dumps(payload, indent=2)

    def close(self):
        self.conn.close()


if __name__ == "__main__":
    mgr = MemoryManager(max_messages_per_user=3)
    for i in range(1, 6):
        mgr.add_message("user_bob", "user", f"Bob message {i}")
    mgr.add_message("user_alice", "user", "Alice message 1")
    print("Bob exported JSON (capped at 3):")
    print(mgr.export_session("user_bob"))
    print("Alice exported JSON:")
    print(mgr.export_session("user_alice"))
    mgr.close()
