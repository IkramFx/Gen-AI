from dataclasses import dataclass
import contextlib, importlib.util, io
from pathlib import Path as _Path
_spec153 = importlib.util.spec_from_file_location("m15_3", _Path(__file__).with_name("15.3 Embedding and Indexing Pipeline.py"))
_mod153 = importlib.util.module_from_spec(_spec153)
with contextlib.redirect_stdout(io.StringIO()):
    _spec153.loader.exec_module(_mod153)
embed_texts = _mod153.embed_texts
@dataclass
class RetrievedChunk:
    text:       str
    doc_id:     str
    chunk_index: int
    score:      float
    metadata:   dict
class RAGRetriever:
    """
    Retrieves relevant chunks from a ChromaDB collection.
    Supports semantic search and metadata pre-filtering.
    """
    def __init__(self, collection):
        self._collection = collection
    def retrieve(
        self,
        query: str,
        k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[RetrievedChunk]:
        """Embed the query and return the top-k most relevant chunks."""
        q_embedding = embed_texts([query])[0]
        query_kwargs: dict = {
            "query_embeddings": [q_embedding],
            "n_results":        min(k, self._collection.count()),
            "include":          ["documents", "distances", "metadatas"],
        }
        if metadata_filter:
            query_kwargs["where"] = metadata_filter
        results = self._collection.query(**query_kwargs)
        chunks = []
        for text, dist, meta in zip(
            results["documents"][0],
            results["distances"][0],
            results["metadatas"][0],
        ):
            # ChromaDB cosine distance: 0 = identical, 2 = opposite
            # Convert to similarity score in [0, 1]
            similarity = 1 - (dist / 2)
            chunks.append(RetrievedChunk(
                text=text,
                doc_id=meta.get("doc_id", ""),
                chunk_index=meta.get("chunk_index", 0),
                score=round(similarity, 4),
                metadata=meta,
            ))
        return sorted(chunks, key=lambda c: c.score, reverse=True)
