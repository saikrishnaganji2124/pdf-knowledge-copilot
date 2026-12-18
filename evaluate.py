"""Run a small, understandable evaluation for the PDF RAG chatbot."""

# Allow modern type annotations without runtime imports.
from __future__ import annotations

# Read command-line arguments and JSON files.
import argparse
import json
# Work with file paths.
from pathlib import Path

# Reuse the production document-processing and retrieval pipeline.
from document_processor import chunk_pages, extract_pdf_pages
from rag_pipeline import answer_question
from retriever import HybridRetriever


def load_questions(path: Path) -> list[dict]:
    """Load questions with expected page numbers and required facts."""

    # Open the evaluation file using UTF-8 so normal text is supported.
    with path.open("r", encoding="utf-8") as file:
        questions = json.load(file)
    # Require a list so a malformed evaluation file fails clearly.
    if not isinstance(questions, list) or not questions:
        raise ValueError("The evaluation file must contain a non-empty JSON list.")
    # Return the question records for evaluation.
    return questions


def evaluate_question(question: dict, retriever: HybridRetriever) -> dict:
    """Evaluate retrieval, citation correctness, and simple answer faithfulness."""

    # Read the question and expected evidence from one evaluation record.
    text = question["question"]
    expected_pages = {int(page) for page in question["expected_pages"]}
    required_facts = [fact.lower() for fact in question.get("required_facts", [])]
    # Retrieve the same context that the application uses.
    sources = retriever.search(text)
    # Collect pages returned by retrieval.
    retrieved_pages = {int(doc.metadata["page"]) for doc in sources}
    # Retrieval succeeds when at least one expected page is returned.
    page_found = bool(expected_pages & retrieved_pages)
    # Generate an answer from the retrieved context.
    answer = answer_question(text, sources)
    # Citation correctness requires an expected page citation in the answer.
    citation_correct = any(f"page {page}" in answer.lower() for page in expected_pages)
    # Find the required facts that the answer did not contain exactly.
    missing_facts = [fact for fact in required_facts if fact not in answer.lower()]
    # Faithfulness passes only when every required fact appears in the answer.
    facts_present = not missing_facts
    # Return both simple pass/fail metrics and debugging details.
    return {
        "question": text,
        "page_found": page_found,
        "citation_correct": citation_correct,
        "answer_faithful": facts_present,
        "missing_facts": missing_facts,
        "retrieved_pages": sorted(retrieved_pages),
        "answer": answer,
    }


def main() -> None:
    """Process one PDF and print a simple evaluation summary."""

    # Define the two required command-line arguments.
    parser = argparse.ArgumentParser(description="Evaluate the PDF RAG chatbot.")
    parser.add_argument("pdf", type=Path, help="Path to the PDF used for evaluation.")
    parser.add_argument("questions", type=Path, help="Path to your JSON evaluation questions.")
    args = parser.parse_args()
    # Read the PDF bytes and create page-aware chunks.
    pages = extract_pdf_pages(args.pdf.read_bytes(), args.pdf.name)
    chunks = chunk_pages(pages, 700, 100)
    # Build the same hybrid retriever used by the Streamlit application.
    retriever = HybridRetriever(chunks, "evaluation-document")
    # Evaluate every question in the dataset.
    results = [evaluate_question(question, retriever) for question in load_questions(args.questions)]
    # Count successful results for each simple metric.
    total = len(results)
    page_score = sum(result["page_found"] for result in results) / total
    citation_score = sum(result["citation_correct"] for result in results) / total
    faithfulness_score = sum(result["answer_faithful"] for result in results) / total
    # Print one summary that is easy to understand and report.
    print(f"Questions evaluated: {total}")
    print(f"Correct page found: {page_score:.0%}")
    print(f"Citation accuracy: {citation_score:.0%}")
    print(f"Answer faithfulness: {faithfulness_score:.0%}")
    # Print per-question details so weak cases can be improved.
    for result in results:
        print(f"\nQuestion: {result['question']}")
        print(f"Pages retrieved: {result['retrieved_pages']}")
        print(f"Page found: {result['page_found']}")
        print(f"Citation correct: {result['citation_correct']}")
        print(f"Answer faithful: {result['answer_faithful']}")
        print(f"Missing facts: {result['missing_facts']}")
        print(f"Generated answer: {result['answer']}")


# Run the evaluator only when this file is called directly.
if __name__ == "__main__":
    main()
