"""Grounded answer generation and citation formatting."""

# Keep type annotations readable without runtime imports.
from __future__ import annotations

# Use the configured local chat model.
from langchain_ollama import ChatOllama

# Read the selected model and server settings.
from config import settings


def answer_question(query: str, documents: list) -> str:
    """Answer only from retrieved chunks and require inline page citations."""

    # Refuse to invent an answer when retrieval found no supporting context.
    if not documents:
        return "I could not find supporting information in the uploaded document."

    # Label every context block with its source and page for traceable citations.
    context = "\n\n".join(
        f"[{doc.metadata['source']} — page {doc.metadata['page']} — {doc.metadata['chunk_id']}]\n"
        f"{doc.page_content}"
        for doc in documents
    )
    # Tell the model to use only the retrieved PDF text and cite page numbers.
    prompt = f"""You are a document-grounded support assistant.
Use only the supplied PDF context. Do not use outside knowledge.
If any context line directly answers the question, answer it directly even if the PDF text
contains table markers such as check marks, crosses, or the word 'No'. Do not refuse when
the answer is present in the context. Refuse only when no retrieved context is relevant.
Every factual paragraph must end with one or more citations in the format [page N].
Do not invent page numbers or sources. Keep the answer concise.

Question: {query}

PDF context:
{context}
"""
    # Use deterministic generation so the same evidence gives consistent answers.
    llm_kwargs = {"model": settings.chat_model, "temperature": 0}
    if settings.ollama_base_url:
        # Connect to a custom Ollama server when configured.
        llm_kwargs["base_url"] = settings.ollama_base_url
    # Send the grounded prompt to Ollama and return only the answer text.
    return ChatOllama(**llm_kwargs).invoke(prompt).content
