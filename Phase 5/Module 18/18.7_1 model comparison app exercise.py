"""Module 18 Exercise 1: Model Comparison Streamlit App."""

import asyncio
import os
import time
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Model Comparison", layout="wide")
st.title("Model Comparison (Side-by-Side)")

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY", "dummy"))


async def call_model(model_name: str, prompt: str) -> dict:
    def _sync_call():
        t0 = time.perf_counter()
        resp = client.chat.completions.create(
            model=model_name,
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
        ms = round((time.perf_counter() - t0) * 1000, 1)
        usage = getattr(resp, "usage", None)
        return {
            "model": model_name,
            "text": resp.choices[0].message.content,
            "latency_ms": ms,
            "tokens": (getattr(usage, "prompt_tokens", 0) + getattr(usage, "completion_tokens", 0)) if usage else 0,
        }

    return await asyncio.to_thread(_sync_call)


async def compare_models(m1: str, m2: str, prompt: str):
    return await asyncio.gather(call_model(m1, prompt), call_model(m2, prompt))


prompt = st.text_input("Enter a prompt to compare two models:")
if st.button("Compare") and prompt:
    res1, res2 = asyncio.run(compare_models("gpt-4o-mini", "gpt-4o", prompt))
    c1, c2 = st.columns(2)
    for col, r in ((c1, res1), (c2, res2)):
        with col:
            st.subheader(r["model"])
            st.metric("Latency (ms)", r["latency_ms"])
            st.metric("Total Tokens", r["tokens"])
            st.write(r["text"])
