"""Reopen the enriched collection without regenerating OCR or embeddings."""

from hashlib import sha256

import chromadb

from embeddings.embed_pdf_chunks import ChunkRecord
from embeddings.embedding_experiment import MODEL_NAME, VECTOR_DIMENSIONS
from ingestion.pdf_loader import DEFAULT_PDF

from .chroma_experiment import CHROMA_DIRECTORY, COLLECTION_NAME
from .store_enriched_invoice_records import (
    EXPECTED_PAGE_STATUSES,
    EXPECTED_RECORD_COUNT,
    OCR_COLLECTION_NAME,
    collection_fingerprint,
    read_records,
    records_digest,
    validate_enriched_records,
)


# Reopen the OCR-specific index and validate the stored records against the
# expected enriched fixture. Verify OCR provenance and chunk identity to ensure
# persistence retained the observations and their associated source references.
def verify_enriched_invoice_records() -> list[ChunkRecord]:
    client = chromadb.PersistentClient(path=CHROMA_DIRECTORY)
    collection = client.get_collection(name=OCR_COLLECTION_NAME, embedding_function=None)
    baseline = client.get_collection(name=COLLECTION_NAME, embedding_function=None)
    manifest = collection.metadata or {}
    document_hash = sha256(DEFAULT_PDF.read_bytes()).hexdigest()
    if (
        manifest.get("document_sha256") != document_hash
        or manifest.get("embedding_model") != MODEL_NAME
        or manifest.get("expected_records") != EXPECTED_RECORD_COUNT
        or manifest.get("baseline_collection") != COLLECTION_NAME
    ):
        raise ValueError("The enriched collection manifest does not match the expected snapshot.")
    if (collection.configuration.get("hnsw") or {}).get("space") != "l2":
        raise ValueError("Unexpected enriched collection distance metric.")
    if collection.configuration.get("embedding_function") is not None:
        raise ValueError("Expected explicitly supplied embeddings with no collection embedding function.")
    records = read_records(collection)
    validate_enriched_records(records, document_hash)
    if records_digest(records) != manifest.get("records_sha256"):
        raise ValueError("Enriched text, metadata or embeddings changed since insertion.")
    if baseline.count() != 8 or collection_fingerprint(baseline) != manifest.get("baseline_sha256"):
        raise ValueError("Baseline invoice_chunks differs from its pre-insertion snapshot.")
    return records


# Purpose: Verify saved OCR evidence.
# Why: Allow the verify enriched invoice records workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output.
# Design: Use the module workflow and report its result.
def main() -> None:
    records = verify_enriched_invoice_records()
    print("Persistence verification: PASSED (existing collection reopened)")
    print(f"Collection: {OCR_COLLECTION_NAME}")
    print(f"Stored records: {len(records)}")
    print(f"Embedding dimensions: {VECTOR_DIMENSIONS}")
    for page in EXPECTED_PAGE_STATUSES:
        ocr_record = next(record for record in records if record["chunk_id"] == f"sample-p{page}-c2")
        metadata = ocr_record["metadata"]
        print(f"\nPage {page + 1} | ID: {ocr_record['chunk_id']}")
        print(f"Source: {metadata['source']} | Start index: {metadata['start_index']}")
        print(f"OCR engine: {metadata['ocr_engine']} | Image index: {metadata['ocr_image_index']}")
        print(f"Raw OCR text: {metadata['ocr_raw_text']!r} | Status term: {metadata['ocr_status_terms']}")
        print(f"Document SHA-256: {metadata['document_sha256']}")
        print(f"Image SHA-256: {metadata['ocr_image_sha256']}")
    print("\nOCR metadata and complete record fingerprint: PASSED")
    print("Baseline invoice_chunks: 8 records, unchanged")


if __name__ == "__main__":
    main()
