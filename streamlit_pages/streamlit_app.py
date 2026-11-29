"""Simple Streamlit UI for the local RAG pipeline."""

import os

import streamlit as st

from query import build_chain


QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
LLM_MODEL = os.getenv("LLM_MODEL", "llama3.1")
COLLECTION = os.getenv("DEFAULT_COLLECTION", "book_agatha_christie")
RETRIEVAL_K = int(os.getenv("DEFAULT_K", "10"))


@st.cache_resource
def get_rag_chain():
    chain, _ = build_chain(
        COLLECTION,
        QDRANT_URL,
        EMBED_MODEL,
        LLM_MODEL,
        RETRIEVAL_K,
        OLLAMA_URL,
    )
    return chain


st.set_page_config(page_title="Ask your book")
st.title("Ask your book")
st.write("Ask a question about the documents indexed in Qdrant.")

with st.form("question_form"):
    question = st.text_area("Ask a question", placeholder="Type your question here")
    submitted = st.form_submit_button("Ask")

if submitted:
    if not question.strip():
        st.warning("Enter a question first.")
    else:
        with st.spinner("Finding an answer..."):
            st.session_state["answer"] = get_rag_chain().invoke(question.strip())

if st.session_state.get("answer"):
    st.subheader("Answer")
    st.markdown(st.session_state["answer"])
