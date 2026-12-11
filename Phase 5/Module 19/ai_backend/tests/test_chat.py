# tests/test_chat.py
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, patch
from src.main import app
client = TestClient(app)
def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] in ("ok", "degraded")
def test_chat_missing_auth():
    response = client.post("/v1/chat", json={"messages": [{"role": "user", "content": "hi"}]})
    assert response.status_code == 403   # missing X-API-Key header
def test_chat_invalid_model():
    response = client.post(
        "/v1/chat",
        headers={"X-API-Key": "dev-key-123"},
        json={"messages": [{"role": "user", "content": "hi"}], "model": "gpt-9000"},
    )
    assert response.status_code == 422   # pydantic validation error
