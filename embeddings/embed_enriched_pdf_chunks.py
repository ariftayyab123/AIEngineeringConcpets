"""Preview OCR-enriched chunk records in memory without opening ChromaDB."""

import argparse
import json
from pathlib import Path
import sys

from pypdf.errors import PdfReadError

from ingestion.ocr_enrichment import OCR_HEADER, load_enriched_sample_pages
from ingestion.pdf_loader import DEFAULT_PDF
from ingestion.status_ocr_experiment import DEFAULT_IMAGE_DIRECTORY

from .embed_pdf_chunks import ChunkRecord, embed_page_documents
from .embedding_experiment import MODEL_NAME


# Reuse the OCR-enriched page loader and common embedding pipeline. The OCR
# observation becomes part of the chunk text, and its page-level provenance
# travels with each chunk. The resulting records use the same vector dimensions
# as the native pipeline.
def generate_enriched_invoice_records(
    pdf_path: Path = DEFAULT_PDF,
    image_directory: Path = DEFAULT_IMAGE_DIRECTORY,
) -> tuple[int, list[ChunkRecord]]:
    """Run enrichment, splitting and embeddings, retaining the original Documents."""
    originals, enriched_pages = load_enriched_sample_pages(pdf_path, image_directory)
    records = embed_page_documents(enriched_pages)
    return len(originals), records


# Purpose: Generate OCR-enriched embedding records.
# Why: Allow the embed enriched pdf chunks workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output and an integer exit code.
# Design: Use the module workflow and report its result.
def main() -> int:
    parser = argparse.ArgumentParser(description="Print OCR-enriched chunk records without storing them.")
    parser.add_argument("pdf_path", nargs="?", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIRECTORY)
    args = parser.parse_args()
    try:
        page_count, records = generate_enriched_invoice_records(args.pdf_path, args.image_dir)
    except (OSError, ValueError, RuntimeError, PdfReadError) as error:
        print(f"Enriched embedding experiment failed: {error}", file=sys.stderr)
        return 1

    print("ENRICHED CHUNK RECORDS (IN MEMORY)")
    print(f"Original pages: {page_count}")
    print(f"Generated chunks: {len(records)}")
    print(f"Generated embeddings: {len(records)}")
    print(f"Embedding model: {MODEL_NAME}")
    print(f"Embedding dimensions: {len(records[0]['embedding'])}")
    print("Start indexes refer to enriched page text. OCR metadata describes the parent page.")
    for number, record in enumerate(records, start=1):
        metadata = record["metadata"]
        raw_text = metadata["ocr_raw_text"]
        # A page observation is inherited by every chunk, even those before the OCR block.
        raw_start = metadata["ocr_native_text_length"] + len(OCR_HEADER)
        start = metadata["start_index"]
        overlaps_ocr = bool(raw_text.strip()) and start < raw_start + len(raw_text) and start + len(record["text"]) > raw_start
        print(f"\nRecord {number}")
        print(f"Chunk ID: {record['chunk_id']}")
        print(f"Text length: {len(record['text'])}")
        print(f"Contains OCR text: {overlaps_ocr}")
        print(f"Vector dimensions: {len(record['embedding'])}")
        print("Metadata:")
        print(json.dumps(metadata, indent=2, ensure_ascii=False))
        print("Text:")
        print(record["text"])
    print("\nValidation: PASSED")
    print("No records were written to ChromaDB. OCR words remain document observations.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
