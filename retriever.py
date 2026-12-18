"""Dense, sparse, and hybrid retrieval for PDF chunks."""

# Keep type annotations readable without runtime imports.
from __future__ import annotations

# Extract useful words, numbers, and API-like terms for BM25.
import re
# Store and combine ranking scores.
from collections import defaultdict

# Use PostgreSQL with pgvector for persistent semantic vector search.
from langchain_postgres import PGVector
# Use LangChain's standard document type.
from langchain_core.documents import Document
# Use Ollama for local embeddings.
from langchain_ollama import OllamaEmbeddings
# Use BM25 for exact keyword matching.
from rank_bm25 import BM25Okapi

# Read model and retrieval settings.
from config import settings


def _tokens(text: str) -> list[str]:
    """Keep words, numbers, error codes, and API-like tokens useful to BM25."""

    # Lowercase the text and keep codes such as HTTP/429 or api/v1/users intact.
    return re.findall(r"[a-zA-Z0-9_./-]+", text.lower())


class HybridRetriever:
    """Build one in-memory index and fuse dense and lexical rankings with RRF."""

    def __init__(self, chunks: list[Document], document_id: str) -> None:
        # Keep the original chunks so sparse results can map back to Documents.
        self.chunks = chunks
        # Build the lexical index once when the uploaded PDF is processed.
        self.bm25 = BM25Okapi([_tokens(doc.page_content) for doc in chunks])
        # Start with the configured local embedding model.
        kwargs = {"model": settings.embedding_model}
        if settings.ollama_base_url:
            # Use a remote Ollama server only when the user configured one.
            kwargs["base_url"] = settings.ollama_base_url
        # Create the embedding client.
        self.embeddings = OllamaEmbeddings(**kwargs)
        # Use a separate PostgreSQL collection for each uploaded PDF.
        collection_name = f"pdf_rag_{document_id[:16]}"
        # Connect to PostgreSQL and create the pgvector collection when needed.
        self.vectorstore = PGVector(
            embeddings=self.embeddings,
            collection_name=collection_name,
            connection=settings.database_url,
            use_jsonb=True,
        )
        # Store the chunks and their page metadata in PostgreSQL.
        self.vectorstore.add_documents(chunks)

    def search(self, query: str, k: int | None = None) -> list[Document]:
        """Return deduplicated chunks ranked by Reciprocal Rank Fusion."""

        # Use the caller's candidate count or the configured default.
        k = k or settings.retrieval_k
        # Retrieve semantically similar chunks from the vector index.
        dense = self.vectorstore.similarity_search(query, k=min(k, len(self.chunks)))
        # Retrieve exact-word matches from the BM25 index.
        sparse_indices = self.bm25.get_top_n(_tokens(query), list(range(len(self.chunks))), n=k)
        # Convert sparse result indices back into document objects.
        sparse = [self.chunks[i] for i in sparse_indices]

        # Store one combined score for every unique chunk ID.
        scores: dict[str, float] = defaultdict(float)
        # Keep the document belonging to each chunk ID.
        by_id: dict[str, Document] = {}
        for results in (dense, sparse):
            for rank, doc in enumerate(results, start=1):
                # RRF rewards chunks that rank well in either or both lists.
                chunk_id = doc.metadata["chunk_id"]
                scores[chunk_id] += 1 / (60 + rank)
                by_id[chunk_id] = doc

        # Sort chunk IDs from the strongest combined score to the weakest.
        ranked = sorted(scores, key=scores.get, reverse=True)
        # Return only the final context chunks and remove duplicates naturally by ID.
        return [by_id[chunk_id] for chunk_id in ranked[: settings.final_k]]
