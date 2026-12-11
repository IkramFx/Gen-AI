"""Module 18 Exercise 2: Basic chat app with JSON conversation export."""

import json
import os
import anthropic
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(page_title="Chat + Export", layout="centered")
st.title("AI Chat with JSON Export")

client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY", "dummy"))

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("Export")
    export_json = json.dumps(st.session_state.messages, indent=2)
    st.download_button(
        "Download Conversation (.json)",
        data=export_json,
        file_name="conversation.json",
        mime="application/json",
    )

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if user_input := st.chat_input("Type a message..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)
    resp = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=512,
        messages=st.session_state.messages,
    )
    reply = resp.content[0].text
    with st.chat_message("assistant"):
        st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})
