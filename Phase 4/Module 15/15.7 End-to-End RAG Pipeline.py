import os
from openai import OpenAI
from anthropic import Anthropic
from dotenv import load_dotenv
import contextlib, importlib.util, io
from pathlib import Path as _Path
def _load_m15(name, fname):
    sp = importlib.util.spec_from_file_location(name, _Path(__file__).with_name(fname))
    m = importlib.util.module_from_spec(sp)
    with contextlib.redirect_stdout(io.StringIO()):
        sp.loader.exec_module(m)
    return m
_m152 = _load_m15("m15_2", "15.2 Chunking Strategies.py")
_m153 = _load_m15("m15_3", "15.3 Embedding and Indexing Pipeline.py")
_m154 = _load_m15("m15_4", "15.4 The Retrieval Pipeline.py")
_m155 = _load_m15("m15_5", "15.5 Context Injection and Prompt Construction.py")
_m156 = _load_m15("m15_6", "15.6 Reranking.py")
Chunk = _m152.Chunk
fixed_char_chunk = _m152.fixed_char_chunk
recursive_split = _m152.recursive_split
sentence_chunk = _m152.sentence_chunk
RAGIndexer = _m153.RAGIndexer
RAGRetriever = _m154.RAGRetriever
RAGPromptBuilder = _m155.RAGPromptBuilder
retrieve_and_rerank = _m156.retrieve_and_rerank
load_dotenv()
openai_client    = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
anthropic_client = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
class RAGPipeline:
    """
    Complete RAG pipeline: index → retrieve → rerank → generate.
    """
    def __init__(
        self,
        indexer:   "RAGIndexer",
        retriever: "RAGRetriever",
        use_reranking: bool = False,
        first_pass_k:  int = 10,
        final_k:       int = 3,
    ):
        self.indexer        = indexer
        self.retriever      = retriever
        self.prompt_builder = RAGPromptBuilder()
        self.use_reranking  = use_reranking
        self.first_pass_k   = first_pass_k
        self.final_k        = final_k
    def add_documents(
        self,
        texts:    list[str],
        doc_ids:  list[str],
        strategy: str = "recursive",
        **chunk_kwargs,
    ) -> None:
        """Chunk, embed, and index a list of documents."""
        all_chunks: list[Chunk] = []
        for text, doc_id in zip(texts, doc_ids):
            if strategy == "fixed":
                chunks = fixed_char_chunk(text, doc_id, **chunk_kwargs)
            elif strategy == "sentence":
                chunks = sentence_chunk(text, doc_id, **chunk_kwargs)
            else:
                chunks = recursive_split(text, doc_id, **chunk_kwargs)
            all_chunks.extend(chunks)
        self.indexer.index_chunks(all_chunks)
    def query(
        self,
        question: str,
        metadata_filter: dict | None = None,
        model: str = "claude-sonnet-4-5",
    ) -> dict:
        """Full RAG query: retrieve → (rerank) → generate → return."""
        # 1. Retrieve
        if self.use_reranking:
            chunks = retrieve_and_rerank(
                question, self.retriever,
                first_pass_k=self.first_pass_k,
                final_k=self.final_k,
            )
        else:
            chunks = self.retriever.retrieve(
                question, k=self.final_k, metadata_filter=metadata_filter
            )
        # 2. Build prompt
        system, user = self.prompt_builder.build(question, chunks)
        # 3. Generate
        if "claude" in model:
            response = anthropic_client.messages.create(
                model=model,
                max_tokens=1024,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            answer = response.content[0].text
        else:
            response = openai_client.chat.completions.create(
                model=model,
                max_tokens=1024,
                messages=[
                    {"role": "system",  "content": system},
                    {"role": "user",    "content": user},
                ],
            )
            answer = response.choices[0].message.content
        return {
            "question":       question,
            "answer":         answer,
            "sources":        [{"doc_id": c.doc_id, "score": c.score} for c in chunks],
            "chunks_used":    len(chunks),
        }
