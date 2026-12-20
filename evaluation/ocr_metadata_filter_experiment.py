"""Compare exact page-level OCR metadata lookup with unfiltered semantic search."""

from copy import deepcopy
import json
from typing import TypedDict

import chromadb
from chromadb import Collection

from embeddings.embed_pdf_chunks import ChunkMetadata
from ingestion.extraction_audit import detect_status_terms
from retrieval.semantic_search import search_invoice_chunks
from vectorstore.chroma_experiment import CHROMA_DIRECTORY, COLLECTION_NAME
from vectorstore.store_enriched_invoice_records import OCR_COLLECTION_NAME, collection_fingerprint
from vectorstore.verify_enriched_invoice_records import verify_enriched_invoice_records

from .ocr_retrieval_experiment import STATUS_QUESTIONS


class StatusMetadataMatch(TypedDict):
    id: str
    text: str
    source: str
    page: int
    metadata: ChunkMetadata


# Purpose: Find chunks with an exact OCR metadata status.
# Why: Compare metadata lookup with semantic search.
# Input: collection (Collection), status (str)
# Output: Sorted list of metadata matches.
# Design: Use equality and require complete unique records.
def get_chunks_by_ocr_status(collection: Collection, status: str) -> list[StatusMetadataMatch]:
    """Return unranked exact metadata matches for a known uppercase status term.

    This field describes a parent-page OCR observation. A matching chunk need
    not itself contain that OCR text, and no semantic distance is calculated.
    """
    if not isinstance(status, str) or status not in STATUS_QUESTIONS:
        raise ValueError("Status must be PAID, UNPAID, REFUNDED or CANCELLED.")
    result = collection.get(
        where={"ocr_status_terms": {"$eq": status}},
        include=["documents", "metadatas"],
    )
    ids = result["ids"]
    if not ids:
        return []
    documents, metadata = result["documents"], result["metadatas"]
    if documents is None or metadata is None or len(set(ids)) != len(ids):
        raise ValueError("Metadata lookup did not return complete, unique records.")
    matches: list[StatusMetadataMatch] = []
    for record_id, text, details in zip(ids, documents, metadata, strict=True):
        if not isinstance(record_id, str) or not record_id.strip() or not isinstance(text, str) or not text.strip():
            raise ValueError("Metadata match is missing a usable ID or text.")
        source = details.get("source") if details is not None else None
        page = details.get("page") if details is not None else None
        if not isinstance(source, str) or not source.strip() or type(page) is not int or page < 0:
            raise ValueError(f"Metadata match {record_id} has invalid source or page metadata.")
        if details.get("ocr_status_terms") != status:
            raise ValueError(f"Metadata match {record_id} does not equal requested status {status}.")
        matches.append({
            "id": record_id, "text": text, "source": source, "page": page,
            "metadata": deepcopy(details),
        })
    # This is display ordering, not a relevance ranking.
    return sorted(matches, key=lambda match: (match["page"], match["id"]))


# Purpose: Print the metadata match and supporting text.
# Why: Inspect whether the chunk contains the observed OCR evidence.
# Input: text (str), metadata (ChunkMetadata), status (str)
# Output: Console output.
# Design: Display status and source evidence together.
def _print_evidence(text: str, metadata: ChunkMetadata, status: str) -> None:
    print(f"Requested complete status word in chunk text: {status in detect_status_terms(text)}")
    print("Parent-page OCR metadata:")
    print(json.dumps({
        key: value for key, value in metadata.items()
        if key.startswith("ocr_") or key in ("source", "page", "start_index", "document_sha256")
    }, indent=2, ensure_ascii=False))
    print(f"Text:\n{text}")


# Purpose: Compare exact OCR metadata and semantic retrieval.
# Why: Allow the ocr metadata filter experiment workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output.
# Design: Validation: A collection changed during the metadata filtering experiment.
def main() -> None:
    verify_enriched_invoice_records()
    client = chromadb.PersistentClient(path=CHROMA_DIRECTORY)
    collection = client.get_collection(name=OCR_COLLECTION_NAME, embedding_function=None)
    baseline = client.get_collection(name=COLLECTION_NAME, embedding_function=None)
    before = {item.name: collection_fingerprint(item) for item in (baseline, collection)}
    print("EXACT OCR METADATA FILTER VERSUS SEMANTIC SEARCH")
    print(f"Collection: {collection.name} | Stored records: {collection.count()}")
    print("Statuses are supplied explicitly for this experiment, not extracted from questions.")
    print("Exact lookup returns all matching chunks without distances or relevance ranking.")
    print("Page metadata is inherited; a metadata match alone does not put OCR text in a chunk.")
    summaries: list[str] = []
    for status, question in STATUS_QUESTIONS.items():
        print(f"\nRequested status: {status}\nQuestion: {question}")
        semantic = search_invoice_chunks(question, limit=3, collection=collection)
        exact = get_chunks_by_ocr_status(collection, status)
        print("\nSemantic search: unfiltered top three")
        if not semantic:
            print("No semantic results.")
        for rank, result in enumerate(semantic, start=1):
            metadata = result.get("metadata")
            if metadata is None:
                raise ValueError(f"Semantic result {result['id']} is missing OCR metadata.")
            print(f"\nRank {rank} | ID: {result['id']} | Distance: {result['distance']:.9f}")
            print(f"Source: {result['source']} | PDF page: {result['page'] + 1} | Page index: {result['page']}")
            _print_evidence(result["text"], metadata, status)
        print(f"\nExact metadata lookup: ocr_status_terms == {status!r}")
        if not exact:
            print("No exact metadata matches.")
        for match in exact:
            print(f"\nMatch ID: {match['id']} | Source: {match['source']} | PDF page: {match['page'] + 1}")
            _print_evidence(match["text"], match["metadata"], status)
        semantic_text_ids = [result["id"] for result in semantic if status in detect_status_terms(result["text"])]
        exact_text_ids = [match["id"] for match in exact if status in detect_status_terms(match["text"])]
        pages = sorted({match["page"] + 1 for match in exact})
        summaries.append(
            f"{status}: semantic top-3 text matches={semantic_text_ids}; "
            f"exact metadata matches={len(exact)}, PDF pages={pages}; "
            f"exact results containing status text={exact_text_ids}"
        )
    print("\nCOMPARISON SUMMARY (text matches use complete status words)")
    for summary in summaries:
        print(summary)
    after = {item.name: collection_fingerprint(item) for item in (baseline, collection)}
    if before != after:
        raise ValueError("A collection changed during the metadata filtering experiment.")
    print("\nRead-only verification: both collection fingerprints unchanged.")
    print("Agent search_invoices still defaults to invoice_chunks.")
    print("Exact metadata equality does not independently verify payment or OCR accuracy.")


if __name__ == "__main__":
    main()
