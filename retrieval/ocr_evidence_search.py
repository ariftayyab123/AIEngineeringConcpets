"""Retrieve OCR-observed status evidence without drawing invoice payment conclusions."""

import argparse
from copy import deepcopy
import json
import re
from typing import TypedDict

from embeddings.embed_pdf_chunks import ChunkMetadata
from ingestion.extraction_audit import detect_status_terms
from ingestion.ocr_enrichment import OCR_HEADER
from vectorstore.chroma_experiment import OCR_COLLECTION_NAME, open_collection


SUPPORTED_STATUSES = ("PAID", "UNPAID", "REFUNDED", "CANCELLED")
OCR_MARKER = OCR_HEADER.strip()
SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")


class OcrStatusEvidence(TypedDict):
    id: str
    text: str
    ocr_status: str
    source: str
    page: int
    metadata: ChunkMetadata


# Use exact metadata equality for a requested status in the controlled
# vocabulary. Candidate chunks can inherit page-level OCR metadata even when
# their own text contains no OCR observation. Validate the observation marker,
# complete status term, source, page and provenance before returning only
# usable status evidence.
def search_ocr_status_evidence(status: str) -> list[OcrStatusEvidence]:
    """Return validated OCR evidence for a controlled uppercase status term.

    Invalid candidates, including native chunks with inherited OCR metadata,
    are omitted. Misaligned response arrays and database failures propagate.
    Pages remain zero-based; results are unranked document observations, not a
    final payment state for an invoice. Hash checks validate format, not trust.
    """
    if not isinstance(status, str) or status not in SUPPORTED_STATUSES:
        raise ValueError("Status must be PAID, UNPAID, REFUNDED or CANCELLED.")
    collection = open_collection(OCR_COLLECTION_NAME)
    records = collection.get(
        where={"ocr_status_terms": {"$eq": status}},
        include=["documents", "metadatas"],
    )
    ids, documents, metadata = records["ids"], records["documents"], records["metadatas"]
    if not ids:
        if documents or metadata:
            raise ValueError("OCR lookup returned misaligned record arrays.")
        return []
    if documents is None or metadata is None or not (len(ids) == len(documents) == len(metadata)):
        raise ValueError("OCR lookup returned misaligned record arrays.")

    evidence: list[OcrStatusEvidence] = []
    seen_ids: set[str] = set()
    for record_id, text, details in zip(ids, documents, metadata, strict=True):
        if not isinstance(record_id, str) or not record_id.strip():
            continue
        if record_id in seen_ids:
            raise ValueError("OCR lookup returned duplicate record IDs.")
        seen_ids.add(record_id)
        if not isinstance(text, str) or not isinstance(details, dict):
            continue
        source, page = details.get("source"), details.get("page")
        if not isinstance(source, str) or not source.strip() or type(page) is not int or page < 0:
            continue
        if (
            details.get("ocr_status_terms") != status
            or details.get("ocr_status_state") != "detected"
            or details.get("ocr_engine") != "RapidOCR"
        ):
            continue
        if any(
            not isinstance(details.get(key), str) or SHA256_PATTERN.fullmatch(details[key]) is None
            for key in ("ocr_image_sha256", "document_sha256")
        ):
            continue
        # A page-level status field does not prove that this chunk contains OCR.
        if text.count(OCR_MARKER) != 1:
            continue
        _, _, observation = text.partition(OCR_MARKER)
        raw_text = details.get("ocr_raw_text")
        if (
            not isinstance(raw_text, str) or not raw_text.strip()
            or detect_status_terms(observation) != [status]
            or detect_status_terms(raw_text) != [status]
            or observation.strip() != raw_text.strip()
        ):
            continue
        evidence.append({
            "id": record_id,
            "text": text,
            "ocr_status": status,
            "source": source,
            "page": page,
            "metadata": deepcopy(details),
        })
    return sorted(evidence, key=lambda item: (item["source"], item["page"], item["id"]))


# Purpose: Inspect exact OCR status evidence.
# Why: Allow the ocr evidence search workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output.
# Design: Use the module workflow and report its result.
def main() -> None:
    parser = argparse.ArgumentParser(description="Read validated OCR status evidence from the existing collection.")
    parser.add_argument("statuses", nargs="*", metavar="STATUS", help="Controlled OCR statuses; defaults to all four.")
    statuses = parser.parse_args().statuses or list(SUPPORTED_STATUSES)
    if any(status not in SUPPORTED_STATUSES for status in statuses):
        parser.error(f"statuses must be selected from: {', '.join(SUPPORTED_STATUSES)}")
    print(f"Collection: {OCR_COLLECTION_NAME}")
    for status in statuses:
        records = search_ocr_status_evidence(status)
        print(f"\nRequested OCR status: {status} | Validated evidence records: {len(records)}")
        for record in records:
            print(f"ID: {record['id']} | Source: {record['source']} | PDF page: {record['page'] + 1} | Page index: {record['page']}")
            print(f"Text:\n{record['text']}")
            print("OCR/source metadata:")
            print(json.dumps(record["metadata"], indent=2, ensure_ascii=False))
    print("\nThese are OCR observations; differing page stamps do not establish one invoice-wide payment state.")


if __name__ == "__main__":
    main()
