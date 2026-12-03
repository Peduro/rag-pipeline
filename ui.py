import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Pipeline", page_icon=":page_facing_up:")
st.title("Ask your documents")


def api(method: str, path: str, **kwargs):
    try:
        response = requests.request(method, f"{API_URL}{path}", timeout=120, **kwargs)
    except requests.exceptions.ConnectionError:
        st.error(f"Can't reach the API at {API_URL}. Start it with: uvicorn api:app")
        st.stop()
    if not response.ok:
        st.error(f"API error {response.status_code}: {response.json().get('detail', response.text)}")
        st.stop()
    return response.json()


with st.sidebar:
    st.header("Documents")
    st.caption(f"{api('GET', '/health')['chunks']} chunks indexed")
    uploaded = st.file_uploader("Add a document", type=["pdf", "txt", "md", "csv", "docx", "xlsx"])
    if uploaded and st.button("Upload and index"):
        with st.spinner("Indexing..."):
            result = api("POST", "/documents", files={"file": (uploaded.name, uploaded.getvalue())})
        st.success(f"Indexed. {result['chunks']} chunks in the index.")
    top_k = st.slider("Passages to use", 1, 10, 3)

if "messages" not in st.session_state:
    st.session_state.messages = []


def show_sources(sources):
    if sources:
        with st.expander("Sources"):
            for s in sources:
                where = s["source"] + (f", page {s['page']}" if s.get("page") else "")
                st.markdown(f"**[{s['ref']}] {where}** (relevance {s['score']})")
                st.caption(s["text"][:400] + ("..." if len(s["text"]) > 400 else ""))


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        show_sources(message.get("sources"))

if question := st.chat_input("Ask a question about your documents"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching..."):
            result = api("POST", "/ask", json={"question": question, "top_k": top_k})
        st.markdown(result["answer"])
        show_sources(result["sources"])
    st.session_state.messages.append({"role": "assistant", "content": result["answer"],
                                      "sources": result["sources"]})
