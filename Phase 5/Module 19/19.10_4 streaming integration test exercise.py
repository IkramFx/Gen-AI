"""Module 19 Exercise 4: Streaming SSE integration test using httpx.AsyncClient."""

import asyncio
import json
import httpx
from fastapi import FastAPI
from fastapi.responses import StreamingResponse

app = FastAPI()


async def sse_gen():
    tokens = ["Hello", " from", " streaming", " FastAPI!"]
    for t in tokens:
        yield f"data: {json.dumps({'type': 'token', 'content': t})}\n\n"
    yield f"data: {json.dumps({'type': 'done', 'input_tokens': 10, 'output_tokens': len(tokens)})}\n\n"


@app.post("/v1/chat/stream")
async def chat_stream():
    return StreamingResponse(sse_gen(), media_type="text/event-stream")


async def run_integration_test():
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        events = []
        async with client.stream("POST", "/v1/chat/stream") as resp:
            assert resp.status_code == 200
            async for line in resp.aiter_lines():
                if not line:
                    continue
                assert line.startswith("data: "), f"Invalid SSE line: {line}"
                events.append(json.loads(line[6:]))

        assert events[-1]["type"] == "done"
        total_tokens = events[-1]["input_tokens"] + events[-1]["output_tokens"]
        assert total_tokens > 0
        print(f"SSE integration test PASSED: {len(events)} events, total_tokens={total_tokens}")


if __name__ == "__main__":
    asyncio.run(run_integration_test())
