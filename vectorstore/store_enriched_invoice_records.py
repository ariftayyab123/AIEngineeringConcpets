"""Store the reviewed OCR snapshot separately from the active native-text collection."""

from hashlib import sha256
import json
from math import isfinite
import re

import chromadb
import numpy as np

from embeddings.embed_pdf_chunks import ChunkRecord
from embeddings.embedding_experiment import MODEL_NAME, VECTOR_DIMENSIONS
from ingestion.extraction_audit import detect_status_terms
from ingestion.ocr_enrichment import OCR_HEADER
from ingestion.pdf_loader import DEFAULT_PDF
from ingestion.text_splitter import CHUNK_SIZE

from .chroma_experiment import CHROMA_DIRECTORY, COLLECTION_NAME, OCR_COLLECTION_NAME


EXPECTED_RECORD_COUNT = 12
EXPECTED_PAGE_STATUSES = {0: "PAID", 1: "UNPAID", 2: "REFUNDED", 3: "CANCELLED"}


# Purpose: Compute a stable content fingerprint.
# Why: Detect changes to stored evidence.
# Input: records (list[ChunkRecord])
# Output: SHA-256 digest.
# Design: Sort by ID and use float32 vector values.
def records_digest(records: list[ChunkRecord]) -> str:
    """Fingerprint IDs, text, metadata and vectors independent of retrieval order."""
    # Chroma stores vectors as float32; compare the representation that persists.
    payload = [
        {**record, "embedding": np.asarray(record["embedding"], dtype=np.float32).tolist()}
        for record in sorted(records, key=lambda record: record["chunk_id"])
    ]
    encoded = json.dumps(payload, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return sha256(encoded.encode("utf-8")).hexdigest()


# Purpose: Read complete records from Chroma.
# Why: Check persisted evidence after indexing.
# Input: collection (chromadb.Collection)
# Output: List of ChunkRecords.
# Design: Require aligned arrays and the expected count.
def read_records(collection: chromadb.Collection) -> list[ChunkRecord]:
    result = collection.get(include=["documents", "metadatas", "embeddings"])
    documents, metadata, vectors = result["documents"], result["metadatas"], result["embeddings"]
    if documents is None or metadata is None or vectors is None:
        raise ValueError(f"Collection '{collection.name}' did not return complete records.")
    records: list[ChunkRecord] = []
    for record_id, text, details, vector in zip(result["ids"], documents, metadata, vectors, strict=True):
        if not isinstance(text, str) or not text.strip() or details is None:
            raise ValueError(f"Record {record_id} has missing text or metadata.")
        records.append({
            "chunk_id": record_id, "text": text,
            "embedding": np.asarray(vector).tolist(), "metadata": dict(details),
        })
    if len(records) != collection.count():
        raise ValueError(f"Collection '{collection.name}' returned an incomplete record set.")
    return records


# Purpose: Fingerprint evidence and collection settings.
# Why: Detect changes in records or configuration.
# Input: collection (chromadb.Collection)
# Output: SHA-256 digest.
# Design: Use deterministic JSON serialization.
def collection_fingerprint(collection: chromadb.Collection) -> str:
    payload = {
        "records": records_digest(read_records(collection)),
        "metadata": collection.metadata,
        "configuration": collection.configuration,
    }
    return sha256(json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")).hexdigest()


# Purpose: Check the reviewed OCR sample records.
# Why: Protect source and image provenance.
# Input: records (list[ChunkRecord]), document_sha256 (str)
# Output: No value; raises if invalid.
# Design: Require 12 expected IDs, valid vectors, hashes and status metadata.
def validate_enriched_records(records: list[ChunkRecord], document_sha256: str) -> None:
    """Validate this reviewed four-page fixture before insertion and after reopening."""
    expected_ids = {f"sample-p{page}-c{chunk}" for page in EXPECTED_PAGE_STATUSES for chunk in range(3)}
    ids = [record["chunk_id"] for record in records]
    if len(records) != EXPECTED_RECORD_COUNT or len(set(ids)) != len(ids) or set(ids) != expected_ids:
        raise ValueError("Expected the 12 unique reviewed enriched chunk IDs.")
    if re.fullmatch(r"[0-9a-f]{64}", document_sha256) is None:
        raise ValueError("Expected a SHA-256 document fingerprint.")

    page_metadata: dict[int, dict[str, str | int | float | bool]] = {}
    for record in records:
        record_id, text, vector, metadata = record["chunk_id"], record["text"], record["embedding"], record["metadata"]
        if not isinstance(text, str) or not text.strip() or len(text) > CHUNK_SIZE:
            raise ValueError(f"Record {record_id} must contain text within the chunk size limit.")
        if len(vector) != VECTOR_DIMENSIONS or not all(type(value) in (int, float) and isfinite(value) for value in vector):
            raise ValueError(f"Record {record_id} requires {VECTOR_DIMENSIONS} finite numerical values.")
        if not np.isfinite(np.asarray(vector, dtype=np.float32)).all():
            raise ValueError(f"Record {record_id} has values outside the stored vector range.")
        if any(
            not isinstance(key, str) or not key or type(value) not in (str, int, float, bool)
            or (type(value) is float and not isfinite(value))
            for key, value in metadata.items()
        ):
            raise ValueError(f"Record {record_id} requires scalar, finite metadata values.")
        page, start = metadata.get("page"), metadata.get("start_index")
        if type(page) is not int or page not in EXPECTED_PAGE_STATUSES or metadata.get("source") != "sample.pdf":
            raise ValueError(f"Record {record_id} has incorrect source or page metadata.")
        if not record_id.startswith(f"sample-p{page}-c") or type(start) is not int or start < 0:
            raise ValueError(f"Record {record_id} has an incorrect page association or start index.")
        if metadata.get("document_sha256") != document_sha256:
            raise ValueError(f"Record {record_id} belongs to a different PDF snapshot.")
        if type(metadata.get("ocr_enrichment_version")) is not int or metadata["ocr_enrichment_version"] != 1:
            raise ValueError(f"Record {record_id} has an unsupported OCR enrichment version.")
        if metadata.get("ocr_engine") != "RapidOCR" or type(metadata.get("ocr_image_index")) is not int or metadata["ocr_image_index"] != 1:
            raise ValueError(f"Record {record_id} is missing reviewed OCR provenance.")
        image_hash = metadata.get("ocr_image_sha256")
        native_length = metadata.get("ocr_native_text_length")
        if not isinstance(image_hash, str) or re.fullmatch(r"[0-9a-f]{64}", image_hash) is None:
            raise ValueError(f"Record {record_id} is missing its extracted-image fingerprint.")
        if type(native_length) is not int or native_length <= 0:
            raise ValueError(f"Record {record_id} is missing its native-text length.")
        expected_status = EXPECTED_PAGE_STATUSES[page]
        raw = metadata.get("ocr_raw_text")
        if (
            not isinstance(raw, str) or detect_status_terms(raw) != [expected_status]
            or metadata.get("ocr_status_terms") != expected_status or metadata.get("ocr_status_state") != "detected"
        ):
            raise ValueError(f"Record {record_id} does not match the reviewed page OCR status.")
        if record_id.endswith("-c2") and (text != (OCR_HEADER + raw).strip() or start != native_length + 2):
            raise ValueError(f"Record {record_id} does not contain the attributed OCR text at its page offset.")
        inherited = {key: value for key, value in metadata.items() if key != "start_index"}
        if page in page_metadata and page_metadata[page] != inherited:
            raise ValueError(f"Page {page} has inconsistent inherited OCR metadata.")
        page_metadata[page] = inherited


# Purpose: Create and verify the enriched index.
# Why: Preserve the native baseline and store new evidence.
# Input: No explicit arguments.
# Output: Verified Chroma Collection.
# Design: Require the eight baseline records and a new destination.
def store_enriched_invoice_records() -> chromadb.Collection:
    if OCR_COLLECTION_NAME == COLLECTION_NAME:
        raise ValueError("The enriched collection must be separate from the baseline.")
    client = chromadb.PersistentClient(path=CHROMA_DIRECTORY)
    baseline = client.get_collection(name=COLLECTION_NAME, embedding_function=None)
    if baseline.count() != 8:
        raise ValueError("Expected eight existing baseline records.")
    before = collection_fingerprint(baseline)
    if OCR_COLLECTION_NAME in {collection.name for collection in client.list_collections()}:
        raise ValueError(f"Collection '{OCR_COLLECTION_NAME}' already exists. Reuse the verification command; no records were overwritten.")
    space = (baseline.configuration.get("hnsw") or {}).get("space")
    if space != "l2":
        raise ValueError("Expected the baseline's l2 distance metric for this experiment.")

    # Delay OCR/model initialization until the destination and baseline checks pass.
    from embeddings.embed_enriched_pdf_chunks import generate_enriched_invoice_records

    document_hash = sha256(DEFAULT_PDF.read_bytes()).hexdigest()
    page_count, records = generate_enriched_invoice_records()
    if page_count != 4:
        raise ValueError("Expected four reviewed invoice pages.")
    validate_enriched_records(records, document_hash)
    if collection_fingerprint(baseline) != before:
        raise ValueError("The baseline changed during preparation; no enriched collection was created.")
    digest = records_digest(records)
    collection = client.create_collection(
        name=OCR_COLLECTION_NAME,
        embedding_function=None,
        configuration={"hnsw": {"space": space}},
        metadata={
            "embedding_model": MODEL_NAME, "document_sha256": document_hash,
            "expected_records": EXPECTED_RECORD_COUNT, "records_sha256": digest,
            "baseline_collection": COLLECTION_NAME, "baseline_sha256": before,
        },
    )
    collection.add(
        ids=[record["chunk_id"] for record in records],
        documents=[record["text"] for record in records],
        embeddings=[record["embedding"] for record in records],
        metadatas=[dict(record["metadata"]) for record in records],
    )
    stored = read_records(collection)
    validate_enriched_records(stored, document_hash)
    if records_digest(stored) != digest:
        raise ValueError("Stored enriched records do not match the prepared snapshot.")
    if collection_fingerprint(baseline) != before:
        raise ValueError("Baseline verification failed: invoice_chunks changed during insertion.")
    return collection


# Purpose: Build and check the enriched index.
# Why: Allow the store enriched invoice records workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output.
# Design: Use the module workflow and report its result.
def main() -> None:
    try:
        collection = store_enriched_invoice_records()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Enriched insertion failed: {error}") from error
    print(f"Storage: {CHROMA_DIRECTORY}")
    print(f"Collection: {collection.name}")
    print(f"Stored records: {collection.count()}")
    print(f"Embedding dimensions: {VECTOR_DIMENSIONS}")
    print("Stored text, metadata and vector verification: PASSED")
    print("Baseline invoice_chunks: 8 records, unchanged")
    print("Agent retrieval still uses invoice_chunks.")


if __name__ == "__main__":
    main()
