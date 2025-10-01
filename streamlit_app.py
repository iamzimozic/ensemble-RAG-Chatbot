import os
import tempfile
from typing import List

import streamlit as st
from dotenv import load_dotenv

from orchestrator import Orchestrator


load_dotenv()

st.set_page_config(page_title="Ensemble RAG Chatbot", layout="wide")

if "orch" not in st.session_state:
    st.session_state.orch = None
if "index_dir" not in st.session_state:
    st.session_state.index_dir = None
if "history" not in st.session_state:
    st.session_state.history = []  # list of (role, content)

st.title("Ensemble RAG Chatbot")

with st.sidebar:
    st.header("Parameters")
    chunking = st.selectbox("Chunking", ["recursive", "semantic"], index=0)
    k = st.number_input("Top-k", min_value=1, max_value=20, value=4, step=1)
    hybrid = st.checkbox("Hybrid retrieval (BM25 + dense)", value=False)
    dynamic_router = st.checkbox("Dynamic router (LLM decides mode)", value=False)
    length = st.selectbox("Response length", ["short", "medium", "detailed"], index=1)
    style = st.selectbox("Paraphrase style", ["formal", "casual", "bullet_points"], index=0)

    st.divider()
    st.subheader("Ingestion")
    uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)
    persist_dir = st.text_input("Index directory", value=st.session_state.index_dir or "faiss_index_ui")
    ingest_clicked = st.button("Ingest PDFs")

if ingest_clicked:
    if not uploaded_files:
        st.warning("Please upload at least one PDF.")
    else:
        tmp_dir = tempfile.mkdtemp(prefix="rag_pdfs_")
        file_paths: List[str] = []
        for f in uploaded_files:
            out_path = os.path.join(tmp_dir, f.name)
            with open(out_path, "wb") as w:
                w.write(f.read())
            file_paths.append(out_path)
        try:
            orch = Orchestrator(
                index_path=None,
                k=int(k),
                hybrid=hybrid,
                dynamic_router=dynamic_router,
            )
            orch.pipeline.chunking_strategy = chunking
            n_chunks = orch.ingest(file_paths=file_paths, urls=None, persist_path=persist_dir)
            st.session_state.orch = orch
            st.session_state.index_dir = persist_dir
            st.success(f"Ingested {len(file_paths)} files into {persist_dir} with {n_chunks} chunks.")
        except Exception as e:
            st.error(f"Ingestion failed: {e}")

st.divider()

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Chat")
    mode = st.selectbox("Mode", ["qa", "summarize", "verify", "paraphrase"], index=0)
    user_input = st.text_area("Your query or text", height=120, placeholder="Ask a question or paste text to summarize/paraphrase...")
    run_clicked = st.button("Run")

    if run_clicked:
        if not user_input.strip():
            st.warning("Enter a query or text.")
        else:
            if st.session_state.orch is None and st.session_state.index_dir:
                try:
                    st.session_state.orch = Orchestrator(
                        index_path=st.session_state.index_dir,
                        k=int(k),
                        hybrid=hybrid,
                        dynamic_router=dynamic_router,
                    )
                except Exception as e:
                    st.error(f"Failed to initialize orchestrator: {e}")
            try:
                result = (st.session_state.orch or Orchestrator(index_path=None)).run(
                    mode=mode if not dynamic_router else None,
                    query=user_input,
                    style=style,
                    length=length,
                )
                st.session_state.history.append(("user", user_input))
                st.session_state.history.append(("assistant", result.get("output") or result.get("answer") or str(result)))
                st.write("Result:")
                st.json(result)
            except Exception as e:
                st.error(f"Execution failed: {e}")

with col2:
    st.subheader("History")
    for role, content in st.session_state.history[-10:]:
        st.markdown(f"**{role.capitalize()}:** {content}")
