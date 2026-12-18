from document_processor import chunk_pages, extract_pdf_pages


def test_empty_pdf_text_is_rejected():
    # Send invalid bytes and confirm the function raises a useful error.
    try:
        extract_pdf_pages(b"not a pdf", "bad.pdf")
    except ValueError as exc:
        assert "readable PDF" in str(exc)
    else:
        raise AssertionError("Invalid PDF should be rejected")


def test_chunk_metadata_is_preserved():
    # Import the document type used by the chunking function.
    from langchain_core.documents import Document

    # Create one page containing enough text to produce multiple chunks.
    chunks = chunk_pages(
        [Document(page_content="A " * 100, metadata={"source": "x.pdf", "page": 2})],
        chunk_size=30,
        chunk_overlap=5,
    )
    # Confirm that chunking produced output.
    assert chunks
    # Confirm that every chunk still points to the original page.
    assert all(chunk.metadata["page"] == 2 for chunk in chunks)
    # Confirm that every chunk received a traceable ID.
    assert all("chunk_id" in chunk.metadata for chunk in chunks)
