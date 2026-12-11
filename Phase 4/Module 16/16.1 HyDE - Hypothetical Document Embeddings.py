import os
from openai import OpenAI
from anthropic import Anthropic
import numpy as np
from dotenv import load_dotenv
import contextlib, importlib.util, io
from pathlib import Path as _Path
_spec153 = importlib.util.spec_from_file_location("m15_3", _Path(__file__).resolve().parents[1] / "Module 15" / "15.3 Embedding and Indexing Pipeline.py")
_mod153 = importlib.util.module_from_spec(_spec153)
with contextlib.redirect_stdout(io.StringIO()):
    _spec153.loader.exec_module(_mod153)
embed_texts = _mod153.embed_texts
load_dotenv()
openai_client    = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
anthropic_client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
def generate_hypothetical_document(query: str) -> str:
    """
    Ask the LLM to write a short passage that WOULD answer this query.
    This passage is then used for retrieval instead of the query itself.
    """
    response = anthropic_client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=300,
        system="""Write a short, factual passage (3-5 sentences) that would directly answerthe given question. Write as if you are the ideal document that should be retrieved.Be specific and informative. Do not say 'this passage' - just write the content.""",
        messages=[{"role": "user", "content": f"Question:{query}"}],
    )
    return response.content[0].text
def hyde_retrieve(
    query: str,
    retriever: "RAGRetriever",
    k: int = 5,
    use_both: bool = True,
) -> list["RetrievedChunk"]:
    """
    HyDE retrieval:
    1. Generate a hypothetical answer document
    2. Embed the hypothesis
    3. Retrieve using the hypothesis embedding
    If use_both=True, also retrieve with the original query and merge results.
    """
    # Generate hypothesis
    hypothesis = generate_hypothetical_document(query)
    print(f"Hypothesis:{hypothesis[:100]}...")
    # Embed hypothesis for retrieval
    h_embedding  = embed_texts([hypothesis])[0]
    q_embedding  = embed_texts([query])[0]
    # Retrieve with hypothesis embedding
    h_results = retriever._collection.query(
        query_embeddings=[h_embedding], n_results=k,
        include=["documents", "distances", "metadatas"]
    )
    chunks: list[RetrievedChunk] = []
    seen_ids: set[str] = set()
    for text, dist, meta in zip(
        h_results["documents"][0],
        h_results["distances"][0],
        h_results["metadatas"][0],
    ):
        chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
        if chunk_id not in seen_ids:
            seen_ids.add(chunk_id)
            chunks.append(RetrievedChunk(
                text=text, doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(1 - dist / 2, 4), metadata=meta,
            ))
    if use_both:
        # Also retrieve with original query and add unique results
        q_results = retriever._collection.query(
            query_embeddings=[q_embedding], n_results=k,
            include=["documents", "distances", "metadatas"]
        )
        for text, dist, meta in zip(
            q_results["documents"][0],
            q_results["distances"][0],
            q_results["metadatas"][0],
        ):
            chunk_id = f"{meta.get('doc_id')}__{text[:30]}"
            if chunk_id not in seen_ids:
                seen_ids.add(chunk_id)
                chunks.append(RetrievedChunk(
                    text=text, doc_id=meta.get("doc_id", ""),
                    chunk_index=meta.get("chunk_index", 0),
                    score=round(1 - dist / 2, 4), metadata=meta,
                ))
    return sorted(chunks, key=lambda c: c.score, reverse=True)[:k]
