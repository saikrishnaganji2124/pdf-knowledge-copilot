# PDF Knowledge Copilot

A lightweight, local Streamlit chatbot that answers questions from an uploaded PDF and shows page-level source references.

## What it does

1. Upload a PDF in the Streamlit sidebar.
2. Extract text while preserving page numbers.
3. Split text into overlapping, page-aware chunks.
4. Build dense and BM25 indexes.
5. Fuse semantic and keyword results with Reciprocal Rank Fusion.
6. Generate an answer using only retrieved PDF context.
7. Display relevant source pages beside the answer.

The application refuses to guess when the PDF does not contain enough information. Scanned/image-only PDFs are reported clearly because OCR is not enabled in this local version.

## Architecture

```text
PDF upload -> extraction + page metadata -> overlapping chunks
          -> Ollama embeddings -> PostgreSQL/pgvector
          -> BM25 -> RRF -> grounded Ollama answer
          -> answer with page citations
```

## Project structure

```text
.
├── app.py                    # Streamlit interface
├── config.py                 # Central environment/model settings
├── document_processor.py     # PDF extraction, fingerprints, chunking
├── retriever.py              # Dense + BM25 retrieval and RRF
├── rag_pipeline.py           # Grounded answer generation
├── evaluate.py               # Simple retrieval and answer evaluation
├── evaluation_questions.example.json
├── tests/test_document_processor.py
├── .env.example
├── requirements.txt
└── README.md
```

The runnable application is `app.py`; it has no dependency on the old notebook or sample-document workflow.

## Requirements

- Python 3.10+
- PostgreSQL 13+ with the `vector` extension enabled
- Ollama running locally
- Ollama models:

```bash
ollama pull nomic-embed-text
ollama pull mistral-small:latest
```

Create the database and enable pgvector before starting the app:

```sql
CREATE DATABASE pdf_rag;
\c pdf_rag
CREATE EXTENSION IF NOT EXISTS vector;
```

Alternatively, if Docker is installed, start the included PostgreSQL service:

```powershell
docker compose up -d postgres
```

The included `.env` file is configured for this local Docker service.

## Installation

From this project directory:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env  # Run only when .env does not already exist.
```

If PowerShell blocks activation, run commands using `.venv\\Scripts\\python.exe` directly.

## Run

```powershell
streamlit run app.py
```

Then open the local URL shown by Streamlit, upload a PDF, and ask a question.

## Configuration

Copy `.env.example` to `.env` and adjust values when needed:

| Variable | Purpose | Default |
|---|---|---|
| `OLLAMA_BASE_URL` | Ollama server URL | `http://localhost:11434` |
| `EMBEDDING_MODEL` | Embedding model | `nomic-embed-text` |
| `CHAT_MODEL` | Chat model | `mistral-small:latest` |
| `DATABASE_URL` | PostgreSQL + pgvector connection | `postgresql+psycopg://postgres:postgres@localhost:5432/pdf_rag` |
| `CHUNK_SIZE` | Chunk character target | `700` |
| `CHUNK_OVERLAP` | Chunk overlap | `100` |
| `RETRIEVAL_K` | Candidates per retriever | `8` |
| `FINAL_K` | Context chunks sent to the model | `5` |

## Testing

```powershell
.\\.venv\\Scripts\\python.exe -m pytest -q
```

The tests cover invalid PDF handling and preservation of page metadata during chunking. The full model-backed workflow additionally requires Ollama and both configured models.

## Simple evaluation

Copy `evaluation_questions.example.json` to `evaluation_questions.json` and replace the example with 10–20 questions about a PDF. Each question should include the expected page and a few required facts:

```json
[
  {
    "question": "How do I reset my password?",
    "expected_pages": [3],
    "required_facts": ["forgot password", "reset email"]
  }
]
```

Run the evaluator with the same PDF and question file:

```powershell
.\.venv\Scripts\python.exe evaluate.py path\to\document.pdf evaluation_questions.json
```

It reports only three simple metrics:

- Correct page found
- Citation accuracy
- Answer faithfulness

This keeps evaluation understandable and makes it easy to find questions where retrieval or answer generation needs improvement.

## Limitations

- OCR is not included; scanned PDFs need a text layer.
- BM25 candidates are held in memory for the active upload; dense vectors and metadata are stored in PostgreSQL.
- Each uploaded PDF uses a separate pgvector collection identified by its file fingerprint.
- Answers depend on the quality of extracted PDF text and the local model.
- The application is intended for local use and does not yet include authentication or multi-user document isolation.

## Reference boundary

The separate audio-transcript project was used only as a read-only technical reference for document metadata, hybrid retrieval, and RRF-style ranking. No audio-transcription, meeting, Jira, or OpenProject functionality was copied into this application, and the reference project was not modified.
