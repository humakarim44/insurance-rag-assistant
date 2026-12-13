"""Small chat-style web UI that calls the FastAPI backend.

Run the API first (uvicorn app.api:app), then:   streamlit run ui/streamlit_app.py
"""

import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Insurance Policy Assistant", page_icon="🛡️")
st.title("Insurance Policy Assistant")
st.caption("Ask about the Crescent Shield health, motor and travel policies (fictional sample documents).")

EXAMPLES = [
    "What is the waiting period for pre-existing conditions?",
    "How much is the no-claim bonus after three years?",
    "Is skydiving covered on my travel policy?",
]

if "history" not in st.session_state:
    st.session_state.history = []

with st.sidebar:
    st.subheader("Try an example")
    for example in EXAMPLES:
        if st.button(example):
            st.session_state.pending = example

question = st.chat_input("Ask a question about your policy") or st.session_state.pop("pending", None)

if question:
    with st.spinner("Searching the policies..."):
        try:
            response = httpx.post(f"{API_URL}/ask", json={"question": question}, timeout=60)
            response.raise_for_status()
            st.session_state.history.append(response.json())
        except httpx.HTTPError as exc:
            st.error(f"Could not reach the API at {API_URL}: {exc}")

for item in reversed(st.session_state.history):
    with st.chat_message("user"):
        st.write(item["question"])
    with st.chat_message("assistant"):
        st.write(item["answer"])
        if item["sources"]:
            with st.expander(f"Sources ({len(item['sources'])}) - {item['latency_ms']:.0f} ms"):
                for src in item["sources"]:
                    where = src["section"] or (f"page {src['page']}" if src["page"] else "")
                    st.markdown(f"**[{src['number']}] {src['source']}** - {where} (relevance {src['relevance']:.2f})")
                    st.caption(src["snippet"])
