from dataclasses import dataclass
import contextlib, importlib.util, io
from pathlib import Path as _Path
_spec154 = importlib.util.spec_from_file_location("m15_4", _Path(__file__).with_name("15.4 The Retrieval Pipeline.py"))
_mod154 = importlib.util.module_from_spec(_spec154)
with contextlib.redirect_stdout(io.StringIO()):
    _spec154.loader.exec_module(_mod154)
RetrievedChunk = _mod154.RetrievedChunk
@dataclass
class RAGPromptBuilder:
    """
    Assembles the final prompt from a query and retrieved chunks.
    Handles context window budgeting and citation markers.
    """
    system_template: str = """You are a helpful assistant. Answer the user's questionusing ONLY the provided context. If the context does not contain enough informationto answer, say "I don't have enough information to answer that."Do not make up facts. Do not use knowledge outside the provided context."""
    max_context_chars: int = 8000   # rough proxy for token budget
    def build(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        min_score: float = 0.3,
    ) -> tuple[str, str]:
        """
        Returns (system_prompt, user_message).
        Filters low-score chunks and respects context budget.
        """
        # Filter by minimum relevance score
        relevant = [c for c in chunks if c.score >= min_score]
        if not relevant:
            context = "No relevant context found."
        else:
            # Build context with source labels, respect char budget
            context_parts = []
            total_chars   = 0
            for i, chunk in enumerate(relevant):
                source_label = f"[Source{i+1}:{chunk.doc_id}, chunk{chunk.chunk_index}]"
                block        = f"{source_label}\n{chunk.text}"
                if total_chars + len(block) > self.max_context_chars:
                    break
                context_parts.append(block)
                total_chars += len(block)
            context = "\n\n---\n\n".join(context_parts)
        user_message = f"""Context:
{context}
---
Question:{query}"""
        return self.system_template, user_message
# Usage
builder = RAGPromptBuilder()
chunks  = [
    RetrievedChunk("RAG retrieves documents at inference time.", "guide", 0, 0.92, {}),
    RetrievedChunk("Chunking splits documents into embeddable pieces.", "guide", 1, 0.78, {}),
]
system, user = builder.build("How does RAG handle long documents?", chunks)
print("System:", system[:80], "...")
print("\nUser:", user[:200], "...")
