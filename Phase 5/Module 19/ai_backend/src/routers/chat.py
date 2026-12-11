# src/routers/chat.py
from fastapi import APIRouter, Request, HTTPException, Depends
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from typing import Optional, AsyncGenerator, Literal
import json, time, asyncio
router = APIRouter()
# ── Pydantic models (inline for clarity) ─────────────────────────────────────
class Message(BaseModel):
    role:    Literal["user", "assistant"]
    content: str
class ChatRequest(BaseModel):
    messages:      list[Message]
    model:         str   = "claude-sonnet-4-5"
    temperature:   float = 0.7
    max_tokens:    int   = 1024
    system_prompt: Optional[str] = None
    stream:        bool  = False
class ChatResponse(BaseModel):
    response:      str
    model:         str
    input_tokens:  int
    output_tokens: int
    latency_ms:    float
# ── Auth dependency ───────────────────────────────────────────────────────────
from fastapi.security import APIKeyHeader
from fastapi import Security
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=True)
async def verify_api_key(api_key: str = Security(api_key_header)) -> str:
    import os
    valid_keys = set(os.environ.get("API_KEYS", "dev-key-123").split(","))
    if api_key not in valid_keys:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return api_key
# ── Non-streaming endpoint ────────────────────────────────────────────────────
@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    req:     Request,
    api_key: str = Depends(verify_api_key),
) -> ChatResponse:
    start   = time.perf_counter()
    client  = req.app.state.anthropic
    api_messages = [{"role": m.role, "content": m.content} for m in request.messages]
    kwargs: dict = {
        "model":      request.model,
        "max_tokens": request.max_tokens,
        "messages":   api_messages,
    }
    if request.system_prompt:
        kwargs["system"] = request.system_prompt
    response = await client.messages.create(**kwargs)
    return ChatResponse(
        response      = response.content[0].text,
        model         = request.model,
        input_tokens  = response.usage.input_tokens,
        output_tokens = response.usage.output_tokens,
        latency_ms    = round((time.perf_counter() - start) * 1000, 2),
    )
# ── Streaming endpoint (Server-Sent Events) ───────────────────────────────────
async def stream_chat_response(
    client,
    messages:      list[dict],
    model:         str,
    max_tokens:    int,
    system_prompt: Optional[str],
) -> AsyncGenerator[str, None]:
    """
    Yield SSE-formatted events.
    Format: "data: {json}\n\n"
    Client reads: EventSource or fetch with ReadableStream
    """
    try:
        async with client.messages.stream(
            model=model,
            max_tokens=max_tokens,
            messages=messages,
            **({"system": system_prompt} if system_prompt else {}),
        ) as stream:
            async for text in stream.text_stream:
                event = json.dumps({"type": "token", "content": text})
                yield f"data:{event}\n\n"
        # Send final usage stats
        final = await stream.get_final_message()
        done_event = json.dumps({
            "type":          "done",
            "input_tokens":  final.usage.input_tokens,
            "output_tokens": final.usage.output_tokens,
        })
        yield f"data:{done_event}\n\n"
    except Exception as e:
        error_event = json.dumps({"type": "error", "detail": str(e)})
        yield f"data:{error_event}\n\n"
@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    req:     Request,
    api_key: str = Depends(verify_api_key),
) -> StreamingResponse:
    client       = req.app.state.anthropic
    api_messages = [{"role": m.role, "content": m.content} for m in request.messages]
    return StreamingResponse(
        stream_chat_response(
            client        = client,
            messages      = api_messages,
            model         = request.model,
            max_tokens    = request.max_tokens,
            system_prompt = request.system_prompt,
        ),
        media_type = "text/event-stream",
        headers    = {
            "Cache-Control":       "no-cache",
            "X-Accel-Buffering":   "no",   # disable nginx buffering
            "Transfer-Encoding":   "chunked",
        },
    )
