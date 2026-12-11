"""Module 18 Exercise 4: RAG Chat App with live usage analytics in sidebar."""

import time
import streamlit as st

st.set_page_config(page_title="RAG Analytics", layout="wide")
st.title("RAG Chat with Usage Analytics")

if "analytics" not in st.session_state:
    st.session_state.analytics = {"queries": 0, "tokens": 0, "latencies_ms": []}


def record_query(tokens: int, latency_ms: float) -> None:
    st.session_state.analytics["queries"] += 1
    st.session_state.analytics["tokens"] += tokens
    st.session_state.analytics["latencies_ms"].append(latency_ms)


with st.sidebar:
    st.header("Usage Analytics")
    a = st.session_state.analytics
    avg_lat = sum(a["latencies_ms"]) / len(a["latencies_ms"]) if a["latencies_ms"] else 0.0
    st.metric("Total Queries", a["queries"])
    st.metric("Total Tokens", a["tokens"])
    st.metric("Avg Retrieval Latency", f"{avg_lat:.1f} ms")

if q := st.chat_input("Ask a question..."):
    t0 = time.perf_counter()
    time.sleep(0.02)
    lat = round((time.perf_counter() - t0) * 1000, 2)
    record_query(tokens=len(q.split()) * 4 + 40, latency_ms=lat)
    with st.chat_message("user"):
        st.markdown(q)
    with st.chat_message("assistant"):
        st.markdown(f"Answered `{q}` in {lat} ms.")
    st.rerun()
