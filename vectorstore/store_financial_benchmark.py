"""Index a synthetic manifest into a dedicated, versioned Chroma collection."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

import chromadb
from chromadb.errors import NotFoundError
from langsmith import tracing_context

from evaluation.benchmark_manifest import validate_benchmark_manifest
from retrieval.semantic_search import MODEL_NAME, VECTOR_DIMENSIONS, _embedding_model
from vectorstore.chroma_experiment import CHROMA_DIRECTORY

BATCH_SIZE = 32
VERSIONED_NAME = r"financial_benchmark_v(?:[2-9]|[1-9][0-9]+)"


def is_staging_collection(name: str, target: str) -> bool:
    return re.fullmatch(VERSIONED_NAME, target) is not None and re.fullmatch(
        re.escape(target) + r"_stage_[0-9]{3,}", name,
    ) is not None


def manifest_fingerprint(manifest: dict) -> str:
    payload = {key: value for key, value in manifest.items() if key != "dataset_fingerprint"}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return f"sha256:{sha256(encoded).hexdigest()}"


def _valid_vectors(vectors, count: int) -> bool:
    return vectors is not None and len(vectors) == count and all(
        len(vector) == VECTOR_DIMENSIONS and all(map(isfinite, vector)) for vector in vectors
    )


def _expected_records(manifest: dict) -> list[dict]:
    validate_benchmark_manifest(manifest)
    if manifest.get("dataset_fingerprint") != manifest_fingerprint(manifest):
        raise ValueError("Manifest dataset fingerprint does not match its contents.")
    invoices = {(doc["tenant_id"], doc["document_id"]): doc["invoice_number"] for doc in manifest["documents"]}
    return [
        {"id": chunk["chunk_id"], "text": chunk["text"],
         "metadata": {key: chunk[key] for key in ("tenant_id", "document_id", "page", "chunk_id")}
         | {"invoice_number": invoices[chunk["tenant_id"], chunk["document_id"]],
            "source": f"{chunk['document_id']}.pdf"}}
        for chunk in manifest["evidence"]
    ]


def prepare_index_records(manifest: dict) -> list[dict]:
    """Prepare validated evidence records for ChromaDB."""
    records = _expected_records(manifest)
    with tracing_context(enabled=False):
        vectors = _embedding_model().embed_documents([row["text"] for row in records])
    if not _valid_vectors(vectors, len(records)):
        raise ValueError("Invalid benchmark embeddings.")
    return [{**row, "embedding": vector} for row, vector in zip(records, vectors, strict=True)]


def _index_identity(manifest: dict) -> dict:
    return {"dataset_fingerprint": manifest["dataset_fingerprint"], "embedding_model": MODEL_NAME,
            "embedding_dimensions": VECTOR_DIMENSIONS}


def _check_identity(collection, manifest: dict) -> None:
    if any((collection.metadata or {}).get(key) != value for key, value in _index_identity(manifest).items()):
        raise ValueError("Collection fingerprint or model differs. Use a new staging collection.")


def verify_index(collection: chromadb.Collection, manifest: dict) -> dict:
    """Compare all stored pages with the manifest without generating embeddings."""
    expected = {row["id"]: row for row in _expected_records(manifest)}
    _check_identity(collection, manifest)
    count = collection.count()
    if count != len(expected):
        raise RuntimeError(f"Incomplete collection: expected {len(expected)} records, found {count}.")
    seen = set()
    staged = is_staging_collection(collection.name, manifest["target_collection"])
    for offset in range(0, count, BATCH_SIZE):
        stored = collection.get(include=["documents", "metadatas", "embeddings"], limit=BATCH_SIZE, offset=offset)
        ids = stored["ids"]
        texts, metadata = stored["documents"], stored["metadatas"]
        if (len(ids) != min(BATCH_SIZE, count - offset) or texts is None or metadata is None
                or len(texts) != len(ids) or len(metadata) != len(ids)
                or not _valid_vectors(stored["embeddings"], len(ids))):
            raise RuntimeError("Collection read-back verification failed: incomplete page or invalid embeddings.")
        for record_id, text, details in zip(ids, texts, metadata, strict=True):
            row = expected.get(record_id)
            if record_id in seen or row is None:
                raise RuntimeError("Collection read-back verification failed: duplicate or unexpected ID.")
            expected_metadata = row["metadata"]
            # The original, non-staged index stored the chunk ID as its record key only.
            if not staged and isinstance(details, dict) and "chunk_id" not in details:
                expected_metadata = {key: value for key, value in expected_metadata.items() if key != "chunk_id"}
            if text != row["text"] or details != expected_metadata:
                raise RuntimeError("Collection read-back verification failed: text or metadata differs.")
            seen.add(record_id)
    if seen != expected.keys() or collection.count() != count:
        raise RuntimeError("Collection read-back verification failed: record set changed.")
    return {"collection": collection.name, **_index_identity(manifest), "expected_evidence_count": len(expected),
            "actual_evidence_count": count, "unique_chunk_ids": len(seen), "verified": True}


def index_financial_benchmark(manifest_path: str, collection_name: str) -> dict:
    """Index and publish evidence only after full read-back succeeds."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    target = manifest.get("target_collection", "")
    staged = is_staging_collection(collection_name, target)
    if not staged and (collection_name != target or not re.fullmatch(VERSIONED_NAME, collection_name)):
        raise ValueError("Use the manifest's dedicated benchmark collection, version 2 or later.")
    _expected_records(manifest)
    client = chromadb.PersistentClient(path=CHROMA_DIRECTORY)
    try:
        collection = client.get_collection(collection_name, embedding_function=None)
    except NotFoundError:
        records = prepare_index_records(manifest)
        collection = client.create_collection(
            collection_name, embedding_function=None, metadata={**_index_identity(manifest), "verified": False},
        )
        for offset in range(0, len(records), BATCH_SIZE):
            batch = records[offset:offset + BATCH_SIZE]
            collection.add(ids=[row["id"] for row in batch], documents=[row["text"] for row in batch],
                           embeddings=[row["embedding"] for row in batch], metadatas=[row["metadata"] for row in batch])
    else:
        _check_identity(collection, manifest)
        if staged and (collection.metadata or {}).get("verified") is not True:
            raise RuntimeError("Staging collection is unverified. Preserve it and choose a fresh staging name.")
    report = verify_index(collection, manifest)
    info = collection.metadata or {}
    if info.get("verified") is not True:
        collection.modify(metadata={**info, "verified": True})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default=str(Path(__file__).resolve().parents[1] / "evaluation" / "datasets" / "financial_documents_v2.json"))
    parser.add_argument("--collection", default="financial_benchmark_v2_stage_001")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output path.")
    report = json.dumps(index_financial_benchmark(args.manifest, args.collection), indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x", encoding="utf-8") as output:
            output.write(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
