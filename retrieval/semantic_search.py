import argparse
from copy import deepcopy
from functools import cache
from math import isfinite
from numbers import Real
from typing import NotRequired, TypedDict

from chromadb import Collection
from chromadb.api.types import QueryResult, Where
from langchain_huggingface import HuggingFaceEmbeddings
from langsmith import traceable

from embeddings.embed_pdf_chunks import ChunkMetadata
from embeddings.embedding_experiment import MODEL_NAME, VECTOR_DIMENSIONS
from vectorstore.chroma_experiment import open_invoice_collection


DEFAULT_QUESTION = "How much was charged for the monthly membership?"


class InvoiceChunk(TypedDict):
    id: str
    text: str
    source: str
    page: int
    distance: float
    metadata: NotRequired[ChunkMetadata]


# Model initialization is expensive, so the outer functools.cache stores the
# loaded HuggingFaceEmbeddings object for subsequent calls in this Python
# process. A cache hit bypasses the inner traceable initialization wrapper.
# Each worker has its own cache. Document and query embedding models must agree
# on vector space, not merely dimension.
@cache
@traceable(name="embedding-initialization", run_type="chain", process_outputs=lambda _: {})
def _embedding_model() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=MODEL_NAME, model_kwargs={"device": "cpu"})


# Convert one question to a vector using the existing embedding model. The
# traceable wrapper measures actual inference while suppressing raw query
# inputs and vector outputs in this custom span.
@traceable(name="query-embedding", run_type="chain", process_inputs=lambda _: {}, process_outputs=lambda _: {})
def _embed_query(model: HuggingFaceEmbeddings, question: str) -> list[float]:
    return model.embed_query(question)


# Pass a precomputed query vector, result limit and optional metadata filter to
# ChromaDB. Query results are nested because the API accepts a batch of
# vectors. Distances are determined by the collection's configured metric;
# lower distances represent nearer results.
@traceable(name="chromadb-lookup", run_type="chain", process_inputs=lambda _: {}, process_outputs=lambda _: {})
def _query_collection(collection: Collection, vector: list[float], limit: int, *, where: Where | None = None):
    filters = {"where": where} if where is not None else {}
    return collection.query(
        query_embeddings=[vector],
        n_results=limit,
        include=["documents", "metadatas", "distances"],
        **filters,
    )


# Use the cached model to embed the question and reject vectors with the wrong
# dimension or nonfinite values before contacting ChromaDB. This protects the
# database query boundary and ensures consistent input shape.
def _query_vector(question: str) -> list[float]:
    vector = _embed_query(_embedding_model(), question)
    if len(vector) != VECTOR_DIMENSIONS or not all(map(isfinite, vector)):
        raise ValueError(f"Expected a query vector with {VECTOR_DIMENSIONS} finite values.")
    return vector


# Validate the question and result limit, open the original invoice collection
# when none is supplied, then check for an empty collection. Embed the question
# and request the nearest chunks. The parser restores each result to a readable
# evidence record for the agent.
def search_invoice_chunks(
    question: str,
    limit: int = 3,
    *,
    collection: Collection | None = None,
) -> list[InvoiceChunk]:
    """Return ranked chunks; the agent's default remains the native-text collection."""
    question = question.strip()
    if not question:
        raise ValueError("Question must contain text.")
    if type(limit) is not int or limit < 1:
        raise ValueError("Limit must be a positive integer.")

    if collection is None:
        collection = open_invoice_collection()
    count = collection.count()
    if count == 0:
        return []

    results = _query_collection(collection, _query_vector(question), min(limit, count))
    return _parse_chunks(results)


# ChromaDB returns parallel arrays for IDs, documents, metadata and distances,
# nested by input query. Zip the first result batch with strict=True so
# mismatched array lengths cannot silently truncate results. Validate nonempty
# text, source, zero-based page and finite distance. Return evidence
# dictionaries preserving a copy of the metadata.
def _parse_chunks(results: QueryResult) -> list[InvoiceChunk]:
    ids = results["ids"]
    if not ids or not ids[0]:
        return []

    documents = results["documents"]
    metadata = results["metadatas"]
    distances = results["distances"]
    if not documents or not metadata or not distances:
        raise ValueError("Chroma did not return documents, metadata, and distances.")

    chunks: list[InvoiceChunk] = []
    for record_id, text, chunk_metadata, distance in zip(
        ids[0], documents[0], metadata[0], distances[0], strict=True
    ):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Record {record_id} is missing nonempty document text.")
        source = chunk_metadata.get("source") if chunk_metadata is not None else None
        page = chunk_metadata.get("page") if chunk_metadata is not None else None
        if not isinstance(source, str) or not source.strip() or type(page) is not int or page < 0:
            raise ValueError(f"Record {record_id} is missing valid source or page metadata.")
        if isinstance(distance, bool) or not isinstance(distance, Real) or not isfinite(distance):
            raise ValueError(f"Record {record_id} has a distance that is not a finite number.")
        chunks.append(
            {
                "id": record_id, "text": text, "source": source, "page": page,
                "distance": distance, "metadata": deepcopy(chunk_metadata),
            }
        )
    return chunks


# Purpose: Inspect semantic invoice search results.
# Why: Allow the semantic search workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output.
# Design: Use the module workflow and report its result.
def main() -> None:
    parser = argparse.ArgumentParser(description="Search the stored invoice chunks.")
    parser.add_argument("questions", nargs="*", default=[DEFAULT_QUESTION], metavar="QUESTION")
    questions = parser.parse_args().questions
    if any(not question.strip() for question in questions):
        parser.error("Each question must contain text.")

    collection = open_invoice_collection()
    count = collection.count()
    for question in questions:
        try:
            chunks = search_invoice_chunks(question, collection=collection)
        except ValueError as error:
            raise SystemExit(str(error)) from error
        print(f"Question: {question}")
        print(f"Collection: {collection.name}")
        print(f"Stored records: {count}")
        if not chunks:
            print("No invoice chunks found.")
        for rank, chunk in enumerate(chunks, start=1):
            print(f"\nResult {rank}")
            print(f"ID: {chunk['id']}")
            print(f"Distance: {chunk['distance']:.6f}")
            print(f"Source: {chunk['source']}")
            print(f"Page: {chunk['page']}")
            print(f"Text: {chunk['text']}")
        print()


if __name__ == "__main__":
    main()
