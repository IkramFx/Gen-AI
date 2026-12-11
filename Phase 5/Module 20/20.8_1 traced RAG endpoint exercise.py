"""Module 20 Exercise 1: FastAPI RAG endpoint with Tracer spans logged as JSON."""

import json
import time
import uuid
from contextlib import contextmanager
from fastapi import FastAPI
from fastapi.testclient import TestClient


class Tracer:
    def __init__(self):
        self.spans = []

    @contextmanager
    def span(self, name: str, trace_id: str, **attrs):
        t0 = time.perf_counter()
        rec = {"trace_id": trace_id, "span": name, "attrs": dict(attrs)}
        try:
            yield rec
        finally:
            rec["duration_ms"] = round((time.perf_counter() - t0) * 1000, 3)
            self.spans.append(rec)
            print(json.dumps(rec))


app = FastAPI()
tracer = Tracer()


@app.post("/v1/rag/traced")
def traced_rag(query: str = "What is RAG?") -> dict:
    tid = str(uuid.uuid4())[:8]
    with tracer.span("embedding", tid, query=query):
        time.sleep(0.005)
    with tracer.span("retrieval", tid, top_k=5) as s:
        s["attrs"]["hits"] = 3
    with tracer.span("reranking", tid, final_k=2):
        time.sleep(0.003)
    with tracer.span("generation", tid, model="claude-sonnet-4-5"):
        answer = "RAG grounds LLM answers in retrieved context."
    return {"trace_id": tid, "answer": answer}


if __name__ == "__main__":
    client = TestClient(app)
    r = client.post("/v1/rag/traced?query=Explain+RAG")
    print("Response:", r.status_code, r.json())
