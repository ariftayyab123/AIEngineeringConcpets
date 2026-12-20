import sys
from collections import Counter
from copy import deepcopy
from math import isfinite
from pathlib import Path
from typing import NotRequired, TypedDict

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from pypdf.errors import PdfReadError

from ingestion.pdf_loader import DEFAULT_PDF, load_pdf_pages
from ingestion.text_splitter import CHUNK_SIZE, split_pdf_pages

from .embedding_experiment import MODEL_NAME, VECTOR_DIMENSIONS


class ChunkMetadata(TypedDict):
    source: str
    page: int
    start_index: int
    document_sha256: NotRequired[str]
    ocr_enrichment_version: NotRequired[int]
    ocr_engine: NotRequired[str]
    ocr_image_index: NotRequired[int]
    ocr_image_sha256: NotRequired[str]
    ocr_raw_text: NotRequired[str]
    ocr_native_text_length: NotRequired[int]
    ocr_status_terms: NotRequired[str]
    ocr_status_state: NotRequired[str]


class ChunkRecord(TypedDict):
    chunk_id: str
    text: str
    embedding: list[float]
    metadata: ChunkMetadata


# The embedding model returns one vector per input string in the same order.
# Pair that vector with its chunk and validate count, dimension, finiteness and
# page metadata before constructing storage records. The Counter maintains a
# per-page chunk number; IDs such as sample-p0-c1 identify a chunk within this
# fixture. Copy metadata to preserve OCR provenance without mutating the
# original Documents. Input is chunks and aligned vectors; output is
# dictionaries ready for ChromaDB.
def build_records(chunks: list[Document], vectors: list[list[float]]) -> list[ChunkRecord]:
    if len(vectors) != len(chunks):
        raise ValueError(f"Expected {len(chunks)} vectors, received {len(vectors)}.")

    records: list[ChunkRecord] = []
    chunks_per_page: Counter[tuple[str, int]] = Counter()
    # zip associates entries at the same positions; strict=True raises on
    # unequal lengths. enumerate adds a human-readable number starting at 1.
    # Nested tuple unpacking assigns the chunk and its corresponding vector
    # without changing their order.
    for number, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True), start=1):
        if len(vector) != VECTOR_DIMENSIONS:
            raise ValueError(f"Vector {number} has {len(vector)} dimensions. Expected {VECTOR_DIMENSIONS}.")
        if not all(type(value) in (int, float) and isfinite(value) for value in vector):
            raise ValueError(f"Vector {number} contains a value that is not a finite number.")

        source = chunk.metadata.get("source")
        page = chunk.metadata.get("page")
        start_index = chunk.metadata.get("start_index")
        if not isinstance(source, str) or not source or type(page) is not int or page < 0:
            raise ValueError(f"Chunk {number} is missing valid source or page metadata.")
        if type(start_index) is not int:
            raise ValueError(f"Chunk {number} is missing an integer start_index.")

        source_path = Path(source)
        page_key = (source, page)
        chunk_index = chunks_per_page[page_key]
        chunks_per_page[page_key] += 1
        records.append({
            "chunk_id": f"{source_path.stem}-p{page}-c{chunk_index}",
            "text": chunk.page_content,
            "embedding": vector,
            # Keep page provenance; normalize source as the existing retrieval layer expects.
            "metadata": {
                **deepcopy(chunk.metadata),
                "source": source_path.name,
                "page": page,
                "start_index": start_index,
            },
        })

    return records


# This function connects ingestion to vector storage. Index each original page
# by source and page, split the pages, and verify each chunk's exact text and
# inherited metadata against its parent before calling the embedding model.
# embed_documents returns one 384-dimensional vector per chunk. build_records
# then associates vectors with their corresponding text and metadata.
def embed_page_documents(pages: list[Document]) -> list[ChunkRecord]:
    """Split pages and embed the exact chunk text, retaining its page metadata."""
    if not pages:
        raise ValueError("The PDF produced no page Documents.")
    parents: dict[tuple[str, int], Document] = {}
    for page in pages:
        source = page.metadata.get("source")
        index = page.metadata.get("page")
        if not isinstance(source, str) or not source.strip() or type(index) is not int or index < 0:
            raise ValueError("Each page must have valid source and page metadata.")
        key = (source, index)
        if key in parents:
            raise ValueError("Page source and index pairs must be unique.")
        parents[key] = page

    chunks = split_pdf_pages(pages)
    if not chunks:
        raise ValueError("The PDF produced no text chunks.")
    for number, chunk in enumerate(chunks, start=1):
        parent = parents.get((chunk.metadata.get("source"), chunk.metadata.get("page")))
        start = chunk.metadata.get("start_index")
        if parent is None or type(start) is not int or start < 0:
            raise ValueError(f"Chunk {number} cannot be traced to its source page.")
        if not chunk.page_content.strip() or len(chunk.page_content) > CHUNK_SIZE:
            raise ValueError(f"Chunk {number} must contain text and at most {CHUNK_SIZE} characters.")
        if parent.page_content[start:start + len(chunk.page_content)] != chunk.page_content:
            raise ValueError(f"Chunk {number} does not match its source page text.")
        if any(chunk.metadata.get(key) != value for key, value in parent.metadata.items() if key != "start_index"):
            raise ValueError(f"Chunk {number} did not preserve its source page metadata.")
    texts = [chunk.page_content for chunk in chunks]
    model = HuggingFaceEmbeddings(model_name=MODEL_NAME, model_kwargs={"device": "cpu"})
    vectors = model.embed_documents(texts)
    return build_records(chunks, vectors)


# Run the native sample PDF through the reusable loader and embedding pipeline.
# Return the number of page Documents together with the records so the caller
# can report the actual extraction and indexing counts.
def generate_invoice_records() -> tuple[int, list[ChunkRecord]]:
    pages = load_pdf_pages(DEFAULT_PDF)
    return len(pages), embed_page_documents(pages)


# Purpose: Generate native embedding records.
# Why: Allow the embed pdf chunks workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output and an integer exit code.
# Design: Use the module workflow and report its result.
def main() -> int:
    try:
        page_count, records = generate_invoice_records()
    except (OSError, ValueError, PdfReadError) as error:
        print(f"Validation failed: {error}", file=sys.stderr)
        return 1

    print(f"Original pages: {page_count}")
    print(f"Generated chunks: {len(records)}")
    print(f"Generated embeddings: {len(records)}")
    print(f"Embedding dimensions: {len(records[0]['embedding'])}")

    for number, record in enumerate(records, start=1):
        metadata = record["metadata"]
        print(f"\nRecord {number}")
        print(f"Chunk ID: {record['chunk_id']}")
        print(f"Source: {metadata['source']}")
        print(f"Page: {metadata['page']}")
        print(f"Start index: {metadata['start_index']}")
        print(f"Text length: {len(record['text'])}")
        print(f"Vector dimensions: {len(record['embedding'])}")

    print("\nValidation: PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
