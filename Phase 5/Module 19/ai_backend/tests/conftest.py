import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.main import app
from src.routers import chat, rag, health

if not any(getattr(r, "path", None) == "/health" for r in app.routes):
    app.include_router(chat.router, prefix="/v1", tags=["chat"])
    app.include_router(rag.router, prefix="/v1", tags=["rag"])
    app.include_router(health.router, tags=["ops"])

if not hasattr(app.state, "start_time"):
    app.state.start_time = time.time()
if not hasattr(app.state, "anthropic"):
    mock_ant = MagicMock()
    mock_ant.models.list = AsyncMock(return_value=[])
    app.state.anthropic = mock_ant
