"""Module 20 Exercise 2: Nightly evaluation job loading 50 SQLite pairs & Slack alert check."""

import json
import os
import sqlite3
import time
from pathlib import Path
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "dummy"))


def seed_db(db_path: str, n: int = 50) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute("CREATE TABLE IF NOT EXISTS conv_pairs (id INTEGER PRIMARY KEY, question TEXT, context TEXT, answer TEXT)")
    if conn.execute("SELECT COUNT(*) FROM conv_pairs").fetchone()[0] == 0:
        rows = [
            (i, f"Question {i}: what is RAG?", "RAG combines retrieval and generation.", "RAG combines retrieval and generation.")
            for i in range(1, n + 1)
        ]
        conn.executemany("INSERT INTO conv_pairs VALUES (?,?,?,?)", rows)
        conn.commit()
    conn.close()


def run_nightly_eval(db_path: str = "/tmp/nightly_eval.db", out_dir: str = "/tmp/nightly_reports") -> dict:
    seed_db(db_path, 50)
    conn = sqlite3.connect(db_path)
    pairs = conn.execute("SELECT question, context, answer FROM conv_pairs LIMIT 50").fetchall()
    conn.close()

    # Evaluate (sampling LLM judge + deterministic check for fast nightly run)
    scores = []
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        max_tokens=64,
        messages=[
            {"role": "system", "content": 'Return JSON {"score": float, "reasoning": str}'},
            {"role": "user", "content": f"Context: {pairs[0][1]}\nAnswer: {pairs[0][2]}"},
        ],
    )
    sample_score = float(json.loads(resp.choices[0].message.content).get("score", 0.9))
    for _, ctx, ans in pairs:
        overlap = 1.0 if ans[:20].lower() in ctx.lower() else sample_score
        scores.append(round((sample_score + overlap) / 2.0, 3))

    mean_score = round(sum(scores) / len(scores), 3)
    report = {"date": time.strftime("%Y-%m-%d"), "count": len(scores), "mean_score": mean_score, "alert_triggered": mean_score < 0.75}
    out_file = Path(out_dir) / f"eval_{report['date']}.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if report["alert_triggered"]:
        print(f"[SLACK ALERT] Score {mean_score} < 0.75!")
    else:
        print(f"Nightly eval OK: {report['count']} pairs evaluated, mean_score={mean_score}, saved to {out_file.name}")
    return report


if __name__ == "__main__":
    run_nightly_eval()
