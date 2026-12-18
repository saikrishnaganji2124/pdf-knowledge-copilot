"""Central configuration for the local PDF RAG application."""

# Allow modern type hints to work cleanly across Python versions.
from __future__ import annotations

# Read operating-system environment variables.
import os
# Create a small class that stores application settings.
from dataclasses import dataclass

# Load values from a local .env file when one exists.
from dotenv import load_dotenv

# Read the .env file before creating the settings object.
load_dotenv()


@dataclass(frozen=True)
class Settings:
    """Read model and retrieval settings from environment variables."""

    embedding_model: str = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")  # Model used to turn text into vectors.
    chat_model: str = os.getenv("CHAT_MODEL", "llama3.2:3b")  # Model used to write the final answer.
    ollama_base_url: str | None = os.getenv("OLLAMA_BASE_URL") or None  # Optional Ollama server address.
    database_url: str = os.getenv("DATABASE_URL", "postgresql+psycopg://postgres:postgres@localhost:5432/pdf_rag")  # PostgreSQL connection string.
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "700"))  # Approximate maximum characters in a chunk.
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "100"))  # Characters shared between neighboring chunks.
    retrieval_k: int = int(os.getenv("RETRIEVAL_K", "8"))  # Candidates requested from each retriever.
    final_k: int = int(os.getenv("FINAL_K", "5"))  # Chunks finally sent to the language model.


# Create one shared settings object for the rest of the application.
settings = Settings()
