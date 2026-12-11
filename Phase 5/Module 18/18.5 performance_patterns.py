# Correct use of @st.cache_resource and @st.cache_data
import streamlit as st
import chromadb
from openai import OpenAI
# @st.cache_resource: for objects that are NOT serialisable
# (API clients, DB connections, loaded models)
# Created once per server process, shared across all sessions
@st.cache_resource
def get_vector_store(persist_dir: str = "/tmp/chroma"):
    client = chromadb.PersistentClient(path=persist_dir)
    return client.get_or_create_collection("docs", metadata={"hnsw:space": "cosine"})
# @st.cache_data: for serialisable data (DataFrames, dicts, lists)
# Cached per unique set of arguments, per session
@st.cache_data(ttl=3600)   # expire after 1 hour
def load_benchmark_results(filepath: str) -> list[dict]:
    import json
    with open(filepath) as f:
        return json.load(f)
# Progress indicators for long operations
def index_with_progress(texts: list[str], filenames: list[str]) -> None:
    progress = st.progress(0, text="Indexing documents...")
    status   = st.empty()
    for i, (text, name) in enumerate(zip(texts, filenames)):
        status.caption(f"Processing{name}...")
        # ... indexing logic ...
        progress.progress((i + 1) / len(texts), text=f"Indexed{i + 1}/{len(texts)}")
    progress.empty()
    status.empty()
    st.success(f"Indexed{len(texts)} documents.")
