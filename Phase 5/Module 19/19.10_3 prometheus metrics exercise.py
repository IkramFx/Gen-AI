"""Module 19 Exercise 3: Prometheus-style metrics endpoint (/metrics)."""

import time
from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse
from fastapi.testclient import TestClient

app = FastAPI()
METRICS = {
    "http_requests_total": 0,
    "http_request_duration_seconds_sum": 0.0,
    "llm_tokens_total": 0,
}


@app.middleware("http")
async def track_metrics(request: Request, call_next):
    t0 = time.perf_counter()
    resp = await call_next(request)
    if request.url.path != "/metrics":
        METRICS["http_requests_total"] += 1
        METRICS["http_request_duration_seconds_sum"] += time.perf_counter() - t0
    return resp


@app.post("/v1/chat")
def fake_chat() -> dict:
    METRICS["llm_tokens_total"] += 42
    return {"reply": "ok", "tokens": 42}


@app.get("/metrics", response_class=PlainTextResponse)
def prometheus_metrics() -> str:
    return (
        f"# TYPE http_requests_total counter\nhttp_requests_total {METRICS['http_requests_total']}\n"
        f"# TYPE http_request_duration_seconds summary\n"
        f"http_request_duration_seconds_sum {METRICS['http_request_duration_seconds_sum']:.6f}\n"
        f"# TYPE llm_tokens_total counter\nllm_tokens_total {METRICS['llm_tokens_total']}\n"
    )


if __name__ == "__main__":
    client = TestClient(app)
    client.post("/v1/chat")
    client.post("/v1/chat")
    r = client.get("/metrics")
    print("GET /metrics:", r.status_code)
    print(r.text.strip())
