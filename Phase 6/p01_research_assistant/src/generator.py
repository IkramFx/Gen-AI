import os
from typing import Generator
import anthropic
from src.retriever import RetrievedChunk
from dotenv import load_dotenv
load_dotenv()
SYSTEM_PROMPT = """You are a research assistant. Answer the user's question using ONLYthe provided source excerpts. Every factual claim must be followed by a citation in theformat [Source N] corresponding to the numbered sources below.Rules:- Only use information from the provided sources.- If the sources don't contain the answer, say: "I don't have enough information to answer that from the provided documents."- Never fabricate citations or facts.- Be thorough but concise."""
def build_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks as numbered sources for the prompt."""
    parts = []
    for i, chunk in enumerate(chunks, start=1):
        header = f"[Source{i}]{chunk.source}"
        if chunk.page:
            header += f", page{chunk.page}"
        parts.append(f"{header}\n{chunk.text}")
    return "\n\n---\n\n".join(parts)
def stream_answer(
    question:      str,
    chunks:        list[RetrievedChunk],
    history:       list[dict],
    model:         str   = "claude-sonnet-4-5",
    max_tokens:    int   = 1536,
    temperature:   float = 0.3,
) -> Generator[str, None, None]:
    """
    Stream the LLM answer token by token.
    Yields text strings. Caller accumulates them.
    """
    client  = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    context = build_context(chunks)
    user_content = f"""Sources:
{context}
---
Question:{question}"""
    messages = list(history) + [{"role": "user", "content": user_content}]
    with client.messages.stream(
        model=model,
        max_tokens=max_tokens,
        system=SYSTEM_PROMPT,
        messages=messages,
    ) as stream:
        for text in stream.text_stream:
            yield text
