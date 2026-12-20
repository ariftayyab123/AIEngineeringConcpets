"""Observe semantic retrieval of status evidence without changing agent routing."""

import json

import chromadb

from ingestion.extraction_audit import detect_status_terms
from retrieval.semantic_search import search_invoice_chunks
from vectorstore.chroma_experiment import CHROMA_DIRECTORY, COLLECTION_NAME
from vectorstore.store_enriched_invoice_records import OCR_COLLECTION_NAME, collection_fingerprint
from vectorstore.verify_enriched_invoice_records import verify_enriched_invoice_records


STATUS_QUESTIONS = {
    "PAID": "Which invoice page is marked PAID?",
    "UNPAID": "Which invoice page is marked UNPAID?",
    "REFUNDED": "Which invoice page is marked REFUNDED?",
    "CANCELLED": "Which invoice page is marked CANCELLED?",
}


# Purpose: Inspect OCR-enriched semantic retrieval.
# Why: Allow the ocr retrieval experiment workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output.
# Design: Validation: A collection changed during the retrieval experiment.
def main() -> None:
    # Verify the persisted snapshot before inspecting query rankings.
    verify_enriched_invoice_records()
    client = chromadb.PersistentClient(path=CHROMA_DIRECTORY)
    collection = client.get_collection(name=OCR_COLLECTION_NAME, embedding_function=None)
    baseline = client.get_collection(name=COLLECTION_NAME, embedding_function=None)
    before = {item.name: collection_fingerprint(item) for item in (baseline, collection)}
    print("OCR STATUS RETRIEVAL EXPERIMENT")
    print(f"Collection: {collection.name} | Stored records: {collection.count()}")
    print("Distance metric: l2 (smaller distances rank first). No status filter or reranking.")
    print("OCR metadata describes the parent page; inspect returned text for actual status evidence.")
    for status, question in STATUS_QUESTIONS.items():
        print(f"\nRequested status: {status}\nQuestion: {question}")
        results = search_invoice_chunks(question, limit=3, collection=collection)
        if not results:
            print("No evidence returned.")
        for rank, result in enumerate(results, start=1):
            metadata = result.get("metadata")
            if metadata is None:
                raise ValueError(f"Result {result['id']} did not retain its OCR metadata.")
            text_statuses = detect_status_terms(result["text"])
            print(f"\nResult {rank} | ID: {result['id']} | Distance: {result['distance']:.6f}")
            print(f"Source: {result['source']} | PDF page: {result['page'] + 1} | Page index: {result['page']}")
            print(f"Status terms in retrieved text: {', '.join(text_statuses) or 'NONE'}")
            print(f"Requested complete status word in text: {status in text_statuses}")
            print("OCR/page metadata:")
            print(json.dumps({
                key: value for key, value in metadata.items()
                if key.startswith("ocr_") or key in ("source", "page", "start_index", "document_sha256")
            }, indent=2, ensure_ascii=False))
            print(f"Retrieved text:\n{result['text']}")
    after = {item.name: collection_fingerprint(item) for item in (baseline, collection)}
    if before != after:
        raise ValueError("A collection changed during the retrieval experiment.")
    print("\nRead-only verification: both collection fingerprints unchanged.")
    print("Agent search_invoices still defaults to invoice_chunks.")
    print("Status words are OCR observations, not independent payment verification.")


if __name__ == "__main__":
    main()
