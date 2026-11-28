"""Streamlit UI for the RAG document chatbot."""

import os
import tempfile
from typing import List

import streamlit as st

# Support Streamlit Cloud secrets as environment variables
try:
    if "MISTRAL_API_KEY" not in os.environ and "MISTRAL_API_KEY" in st.secrets:
        os.environ["MISTRAL_API_KEY"] = st.secrets["MISTRAL_API_KEY"]
except Exception:
    pass

try:
    from rag_chatbot.core import build_vector_store, answer_query
except ImportError:
    from core import build_vector_store, answer_query

st.set_page_config(page_title="📄 RAG Document Chatbot", page_icon="📄", layout="wide")

st.title("📄 RAG Document Chatbot")
st.caption("Upload your documents, ask anything — answers are grounded in your files.")

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "chunks" not in st.session_state:
    st.session_state.chunks = 0
if "docs" not in st.session_state:
    st.session_state.docs = 0
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# ---------------------------------------------------------------------------
# Sidebar: ingestion controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("📥 Ingest Documents")
    uploaded = st.file_uploader(
        "Upload PDF / TXT files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    chunk_size = st.slider("Chunk size (chars)", 300, 2000, 1000, 100)
    chunk_overlap = st.slider("Chunk overlap (chars)", 0, 400, 200, 50)
    k = st.slider("Top-k retrieved chunks", 2, 10, 4)

    if st.button("Build Knowledge Base", type="primary"):
        if not uploaded:
            st.warning("Please upload at least one document.")
        else:
            with st.spinner("Chunking & embedding documents..."):
                paths: List[str] = []
                tmpdir = tempfile.mkdtemp()
                for f in uploaded:
                    p = os.path.join(tmpdir, f.name)
                    with open(p, "wb") as fh:
                        fh.write(f.getvalue())
                    paths.append(p)
                vs, n_chunks, n_docs = build_vector_store(paths, chunk_size, chunk_overlap)
                st.session_state.vector_store = vs
                st.session_state.chunks = n_chunks
                st.session_state.docs = n_docs
                st.session_state.chat_history = []
            st.success(f"Indexed {n_docs} doc(s) → {n_chunks} chunks.")

    if st.session_state.vector_store is not None:
        st.info(f"📚 {st.session_state.docs} docs · {st.session_state.chunks} chunks")

# ---------------------------------------------------------------------------
# Chat area
# ---------------------------------------------------------------------------
st.subheader("💬 Ask a question")
mode = st.radio(
    "Answer mode",
    ["concise", "detailed", "bullets"],
    horizontal=True,
    help="How verbose the answer should be.",
)

question = st.text_input("Your question", placeholder="e.g. What is the refund policy?")

col1, col2 = st.columns([1, 5])
ask = col1.button("Ask", type="primary")
clear = col2.button("Clear chat")

if clear:
    st.session_state.chat_history = []
    st.rerun()

if ask:
    if st.session_state.vector_store is None:
        st.warning("Build the knowledge base first (sidebar).")
    elif not question.strip():
        st.warning("Please enter a question.")
    else:
        with st.spinner("Retrieving & generating answer..."):
            answer, retrieved = answer_query(
                st.session_state.vector_store, question, k=k, mode=mode
            )
        st.session_state.chat_history.append(
            {"q": question, "mode": mode, "a": answer, "sources": retrieved}
        )

# Render history
for item in reversed(st.session_state.chat_history):
    with st.chat_message("user"):
        st.write(item["q"])
        st.caption(f"mode: {item['mode']}")
    with st.chat_message("assistant"):
        st.write(item["a"])
        with st.expander("📎 Retrieved sources"):
            for d in item["sources"]:
                st.markdown(
                    f"**{d.metadata.get('source', 'doc')}** "
                    f"(page {d.metadata.get('page', '-')})\n\n"
                    f"> {d.page_content[:400]}{'...' if len(d.page_content) > 400 else ''}"
                )
