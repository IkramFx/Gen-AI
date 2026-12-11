"""Module 19 Exercise 1: /v1/embed endpoint with max-100 validation and TestClient verification."""

import os
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()
oai = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "dummy"))


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=100)
    model: str = "text-embedding-3-small"


@app.post("/v1/embed")
def embed_endpoint(req: EmbedRequest) -> dict:
    resp = oai.embeddings.create(model=req.model, input=req.texts)
    vectors = [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]
    return {"embeddings": vectors, "count": len(vectors), "dim": len(vectors[0])}


if __name__ == "__main__":
    client = TestClient(app)
    r_ok = client.post("/v1/embed", json={"texts": ["hello rag", "vector search"]})
    print("POST /v1/embed (2 texts):", r_ok.status_code, f"count={r_ok.json()['count']} dim={r_ok.json()['dim']}")
    r_bad = client.post("/v1/embed", json={"texts": ["x"] * 101})
    print("POST /v1/embed (101 texts):", r_bad.status_code, "(expected 422)")
