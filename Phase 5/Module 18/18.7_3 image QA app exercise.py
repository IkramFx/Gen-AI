"""Module 18 Exercise 3: Image Q&A Streamlit App using base64 encoding."""

import base64
import os
import anthropic
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Image Q&A", layout="centered")
st.title("Image Q&A with Claude")

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", "dummy"))

uploaded = st.file_uploader("Upload PNG or JPG", type=["png", "jpg", "jpeg"])
question = st.text_input("Ask a question about the image:")

if uploaded and question and st.button("Ask"):
    raw_bytes = uploaded.read()
    b64 = base64.standard_b64encode(raw_bytes).decode("utf-8")
    media_type = "image/png" if uploaded.name.lower().endswith(".png") else "image/jpeg"
    st.image(raw_bytes, width=320)
    with st.chat_message("assistant"):
        with client.messages.stream(
            model="claude-sonnet-4-5",
            max_tokens=512,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": b64}},
                        {"type": "text", "text": question},
                    ],
                }
            ],
        ) as stream:
            st.write_stream(stream.text_stream)
