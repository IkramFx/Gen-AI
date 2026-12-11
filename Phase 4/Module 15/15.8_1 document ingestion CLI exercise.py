"""Module 15 Exercise 1: Document ingestion CLI (ingest.py)."""

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
import chromadb
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()


@dataclass
class Chunk:
    text: str
    doc_id: str
    chunk_index: int
    char_start: int
    char_end: int


def fixed_char_chunk(text: str, doc_id: str, chunk_size: int = 400, overlap: int = 50) -> list[Chunk]:
    chunks = []
    start, idx = 0, 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(Chunk(text[start:end], doc_id, idx, start, end))
        idx += 1
        start += max(1, chunk_size - overlap)
    return chunks


def recursive_split(text: str, doc_id: str, chunk_size: int = 400, overlap: int = 50) -> list[Chunk]:
    separators = ["\n\n", "\n", ". ", " ", ""]

    def _split(txt: str, seps: list[str]) -> list[str]:
        if not seps or len(txt) <= chunk_size:
            return [txt]
        sep = seps[0]
        parts = txt.split(sep) if sep else list(txt)
        res, cur = [], ""
        for p in parts:
            cand = (cur + sep + p) if cur else p
            if len(cand) > chunk_size and cur:
                res.append(cur)
                cur = p
            else:
                cur = cand
        if cur:
            res.append(cur)
        out = []
        for c in res:
            out.extend(_split(c, seps[1:]) if len(c) > chunk_size else [c])
        return out

    raw = _split(text, separators)
    chunks = []
    for i, c in enumerate(raw):
        if i > 0 and overlap > 0:
            prev = raw[i - 1]
            c = (prev[-overlap:] if len(prev) > overlap else prev) + c
        chunks.append(Chunk(c, doc_id, i, 0, len(c)))
    return chunks


def ingest_directory(
    input_dir: str,
    collection_name: str = "cli_docs",
    chunk_strategy: str = "recursive",
    chunk_size: int = 400,
    overlap: int = 50,
    persist_dir: str = "/tmp/m15_ingest_db",
) -> int:
    root = Path(input_dir)
    files = sorted(list(root.rglob("*.txt")) + list(root.rglob("*.md")))
    if not files:
        print(f"No .txt or .md files found in {input_dir}")
        return 0

    oai = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "dummy"))
    chroma = chromadb.PersistentClient(path=persist_dir)
    col = chroma.get_or_create_collection(collection_name, metadata={"hnsw:space": "cosine"})

    total = 0
    for fpath in files:
        text = fpath.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        chunks = (
            fixed_char_chunk(text, fpath.stem, chunk_size, overlap)
            if chunk_strategy == "fixed"
            else recursive_split(text, fpath.stem, chunk_size, overlap)
        )
        texts = [c.text for c in chunks]
        resp = oai.embeddings.create(model="text-embedding-3-small", input=texts)
        embs = [e.embedding for e in sorted(resp.data, key=lambda x: x.index)]
        col.upsert(
            ids=[f"{c.doc_id}_chunk_{c.chunk_index}" for c in chunks],
            documents=texts,
            embeddings=embs,
            metadatas=[{"source": fpath.name, "chunk_index": c.chunk_index} for c in chunks],
        )
        total += len(chunks)
        print(f"Indexed {fpath.name}: {len(chunks)} chunks")
    print(f"Total in collection '{collection_name}': {col.count()} chunks")
    return total


def main():
    parser = argparse.ArgumentParser(description="Ingest .txt and .md documents into ChromaDB.")
    parser.add_argument("--input-dir", default=None)
    parser.add_argument("--collection", default="cli_docs")
    parser.add_argument("--chunk-strategy", choices=["recursive", "fixed"], default="recursive")
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=50)
    args = parser.parse_args()

    if args.input_dir is None:
        demo_dir = Path(__file__).resolve().parent / "_demo_docs"
        demo_dir.mkdir(exist_ok=True)
        (demo_dir / "rag_intro.md").write_text(
            "# RAG Overview\n\nRetrieval-Augmented Generation combines vector search with LLM generation.\n"
            "Chunking documents with overlap preserves context across boundaries.\n",
            encoding="utf-8",
        )
        (demo_dir / "memory_notes.txt").write_text(
            "Window memory keeps recent turns. Summary memory compresses older context. "
            "Vector memory enables semantic search over long histories.",
            encoding="utf-8",
        )
        args.input_dir = str(demo_dir)

    ingest_directory(args.input_dir, args.collection, args.chunk_strategy, args.chunk_size, args.overlap)


if __name__ == "__main__":
    main()
