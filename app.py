"""Streamlit entry point for the local PDF question-answering application."""

# Keep type annotations readable without runtime imports.
from __future__ import annotations

# Import Streamlit for the web interface.
import streamlit as st

# Load shared model and retrieval settings.
from config import settings
# Import PDF processing helpers.
from document_processor import chunk_pages, extract_pdf_pages, file_fingerprint
# Import grounded answer generation.
from rag_pipeline import answer_question
# Import the hybrid retriever.
from retriever import HybridRetriever


# Configure the browser tab and the centered page layout.
st.set_page_config(page_title="PDF Knowledge Copilot", page_icon="📄", layout="centered")
# Show the application title.
st.title("PDF Knowledge Copilot")
# Explain the purpose of the application to the user.
st.caption("Ask questions about an uploaded PDF with page-level source references.")

# Create the session values the first time the app opens.
if "fingerprint" not in st.session_state:
    # Store the last processed file hash.
    st.session_state.fingerprint = None
    # Store the active hybrid retriever.
    st.session_state.retriever = None
    # Store visible chat messages.
    st.session_state.messages = []

# Put upload controls and settings in the sidebar.
with st.sidebar:
    # Label the upload area.
    st.subheader("Document")
    # Accept only PDF files from the user.
    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    # Clear the conversation without removing the indexed document.
    if st.button("Clear conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    # Separate controls from model information.
    st.divider()
    # Show which embedding model is configured.
    st.caption(f"Embedding: `{settings.embedding_model}`")
    # Show which chat model is configured.
    st.caption(f"Chat model: `{settings.chat_model}`")

# Process a document only when the user has uploaded one.
if uploaded:
    # Read the uploaded PDF into memory.
    pdf_bytes = uploaded.getvalue()
    # Calculate a stable hash for duplicate-upload detection.
    fingerprint = file_fingerprint(pdf_bytes)
    # Rebuild the index only when this is a new PDF.
    if fingerprint != st.session_state.fingerprint:
        try:
            # Show progress while extraction, chunking, and embedding run.
            with st.status("Processing and indexing PDF…", expanded=False):
                # Extract searchable text and preserve page numbers.
                pages = extract_pdf_pages(pdf_bytes, uploaded.name)
                # Split pages into overlapping chunks.
                chunks = chunk_pages(pages, settings.chunk_size, settings.chunk_overlap)
                # Build dense and sparse indexes for the uploaded document.
                # Use the file hash to isolate this PDF in its own PostgreSQL collection.
                st.session_state.retriever = HybridRetriever(chunks, fingerprint)
                # Remember this file so it is not indexed again on every rerun.
                st.session_state.fingerprint = fingerprint
                # Start a fresh conversation for a new document.
                st.session_state.messages = []
        except Exception as exc:
            # Remove the unusable index and show a readable error.
            st.session_state.retriever = None
            st.error(str(exc))

    # Confirm that the document is ready for questions.
    if st.session_state.retriever:
        st.success(f"Indexed **{uploaded.name}**")

# Replay previous messages whenever Streamlit reruns the script.
for message in st.session_state.messages:
    # Render each message with the correct chat role.
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Show the question box only after a document has been indexed.
question = st.chat_input("Ask a question about the PDF…", disabled=st.session_state.retriever is None)
# Handle a new user question.
if question and st.session_state.retriever:
    # Save the question so it remains visible after reruns.
    st.session_state.messages.append({"role": "user", "content": question})
    # Render the user's question immediately.
    with st.chat_message("user"):
        st.markdown(question)
    # Render the assistant response area.
    with st.chat_message("assistant"):
        # Tell the user that retrieval and generation are in progress.
        with st.spinner("Searching the document…"):
            try:
                # Retrieve relevant PDF chunks using dense, sparse, and RRF ranking.
                sources = st.session_state.retriever.search(question)
                # Generate an answer restricted to those retrieved chunks.
                answer = answer_question(question, sources)
                # Display the grounded answer.
                st.markdown(answer)
                # Show source excerpts when retrieval found evidence.
                if sources:
                    # Keep detailed source text collapsed to reduce visual clutter.
                    with st.expander("Sources"):
                        # Display every source page used as context.
                        for doc in sources:
                            st.markdown(
                                f"- **Page {doc.metadata['page']}** — "
                                f"`{doc.metadata['source']}` — {doc.page_content[:280]}…"
                            )
                # Save the answer so it remains visible after the next rerun.
                st.session_state.messages.append({"role": "assistant", "content": answer})
            except Exception as exc:
                # Show model, connection, and retrieval errors in the interface.
                st.error(f"The question could not be answered: {exc}")
