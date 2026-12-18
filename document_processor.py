"""PDF extraction and page-aware chunking."""

# Keep type annotations readable without requiring runtime imports.
from __future__ import annotations

# Create hashes for uploaded files.
import hashlib
# Clean extracted PDF text with regular expressions.
import re

# Store text together with metadata such as the page number.
from langchain_core.documents import Document
# Split long text into smaller overlapping pieces.
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Read PDF files and their pages.
from pypdf import PdfReader


def file_fingerprint(pdf_bytes: bytes) -> str:
    """Return a stable ID used to avoid rebuilding an unchanged document."""

    # A hash lets the interface recognize the same upload and avoid re-indexing it.
    return hashlib.sha256(pdf_bytes).hexdigest()


def extract_pdf_pages(pdf_bytes: bytes, filename: str) -> list[Document]:
    """Extract text while preserving the original one-based PDF page number."""

    # Import this only when the function runs because it is used only for PDF bytes.
    import io

    try:
        # Read the uploaded bytes as a PDF without creating a temporary file.
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except Exception as exc:  # pypdf exposes different errors by version.
        raise ValueError("The uploaded file is not a readable PDF.") from exc

    # Keep one LangChain document for every page that contains text.
    pages: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        # Extract text, then remove extra spaces and blank lines.
        text = (page.extract_text() or "").strip()
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        if text:
            # Preserve the original file name and one-based page number for citations.
            pages.append(
                Document(
                    page_content=text,
                    metadata={"source": filename, "page": page_number},
                )
            )

    if not pages:
        # Explain the likely OCR limitation instead of returning an empty index.
        raise ValueError(
            "No extractable text was found. This may be a scanned/image-only PDF; "
            "OCR is not enabled in this local version."
        )
    # Return only pages that contain searchable text.
    return pages


def chunk_pages(pages: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split pages into overlapping chunks without losing page/source metadata."""

    # Prefer paragraph and sentence boundaries before falling back to characters.
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    # Split each page while automatically copying its metadata to every chunk.
    chunks = splitter.split_documents(pages)
    for index, chunk in enumerate(chunks, start=1):
        # Give every chunk a readable ID for retrieval debugging and citations.
        chunk.metadata["chunk_id"] = f"{chunk.metadata['source']}:{chunk.metadata['page']}:{index}"
    # Return page-aware chunks ready for embedding and retrieval.
    return chunks
