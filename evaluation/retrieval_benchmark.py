"""Measure retrieval with a cold embedding cache and subsequent cache hits."""

import argparse
from datetime import datetime, timezone
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import median
from time import perf_counter

from langsmith import tracing_context

from retrieval.semantic_search import DEFAULT_QUESTION, MODEL_NAME, VECTOR_DIMENSIONS, _embedding_model, search_invoice_chunks
from vectorstore.chroma_experiment import open_invoice_collection
from .retrieval_experiment import CASES, REFERENCE_CHUNKS
from .retrieval_metrics import precision_at_k, recall_at_k


QUERY_LIMIT = 3


# Measure worker initialization after module imports, from collection opening
# through loading and validating a model probe. A nonfinite or
# wrong-dimensional vector prevents readiness. Report startup duration
# separately from warm query latency.
def benchmark_startup() -> dict:
    """Measure worker initialization through a successful readiness probe."""
    if _embedding_model.cache_info().currsize:
        raise RuntimeError("Run startup measurement in a fresh process.")
    with tracing_context(enabled=False):
        started = perf_counter()
        collection = open_invoice_collection()
        count = collection.count()
        vector = _embedding_model().embed_query("Retrieval worker readiness probe")
        if len(vector) != VECTOR_DIMENSIONS or not all(map(isfinite, vector)):
            raise ValueError("The embedding model failed the readiness probe.")
        elapsed = (perf_counter() - started) * 1000
    return {"mode": "startup", "model": MODEL_NAME, "collection": collection.name,
            "collection_count": count, "startup_to_ready_ms": elapsed}


# Require a fresh in-process embedding cache, open the collection once, then
# time the cold search and repeated warm searches on the same question. Compare
# full evidence and ranked IDs. Cache counters verify reuse; median summarizes
# warm observations, while reviewed labels establish precision and recall when
# the fixture matches.
def benchmark_retrieval(question: str, repetitions: int = 5) -> dict:
    """Measure cold and warm retrieval in one process."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must contain text.")
    if type(repetitions) is not int or repetitions < 1:
        raise ValueError("Repetitions must be a positive integer.")
    before = _embedding_model.cache_info()
    if before.currsize:
        raise RuntimeError("Run the benchmark in a fresh process with an empty embedding cache.")
    opened = perf_counter()
    collection = open_invoice_collection()
    collection_open_ms = (perf_counter() - opened) * 1000

    durations = []
    with tracing_context(enabled=False):
        for index in range(repetitions + 1):
            start = perf_counter()
            results = search_invoice_chunks(question, limit=QUERY_LIMIT, collection=collection)
            durations.append((perf_counter() - start) * 1000)
            if index == 0:
                cold_results = results
                results_equal = True
            elif results != cold_results:
                results_equal = False

    after = _embedding_model.cache_info()
    records = collection.get(include=["documents"])
    fingerprints = {
        record_id: sha256(document.encode("utf-8")).hexdigest()
        for record_id, document in zip(records["ids"], records["documents"], strict=True)
    }
    dataset_version = sha256(json.dumps(fingerprints, sort_keys=True).encode("utf-8")).hexdigest()
    quality = {"status": "unreviewed"}
    case = next((case for case in CASES if case["question"] == question.strip()), None)
    if case and fingerprints == REFERENCE_CHUNKS and cold_results and all(
        fingerprints.get(chunk["id"]) == sha256(chunk["text"].encode("utf-8")).hexdigest()
        for chunk in cold_results
    ):
        labels = [int(case["labels"][fingerprints[chunk["id"]]][0]) for chunk in cold_results]
        total = sum(int(case["labels"][digest][0]) for digest in fingerprints.values())
        cutoff = len(labels)
        quality = {"status": "reviewed_single_fixture", "case_id": case["id"], "k": cutoff,
                   "precision": precision_at_k(labels, cutoff),
                   "recall": recall_at_k(labels, cutoff, total) if total else None}
    return {
        "model": MODEL_NAME,
        "collection": collection.name,
        "collection_open_ms": collection_open_ms,
        "collection_count": len(fingerprints),
        "query_limit": QUERY_LIMIT,
        "dataset_version": f"sha256:{dataset_version}",
        "quality": quality,
        "repetitions": repetitions,
        "cold_duration_ms": durations[0],
        "warm_durations_ms": durations[1:],
        "median_warm_ms": median(durations[1:]),
        "cache_hits": after.hits - before.hits,
        "cache_misses": after.misses - before.misses,
        "cold_chunk_ids": [chunk["id"] for chunk in cold_results],
        "retrieval_results_equal": results_equal,
    }


# Purpose: Measure startup or cold and warm retrieval.
# Why: Allow the retrieval benchmark workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output and any requested diagnostic files.
# Design: Validation: Warm retrieval results differed from the cold results.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--startup", action="store_true", help="Measure startup to readiness in a fresh process.")
    args = parser.parse_args()
    stamp = datetime.now(timezone.utc)
    project = Path(__file__).resolve().parents[1]
    output = args.output or project / "data" / "diagnostics" / f"retrieval_benchmark_{stamp:%Y%m%dT%H%M%S%fZ}.json"
    if output.exists():
        parser.error("Choose a new output path.")
    report = benchmark_startup() if args.startup else benchmark_retrieval(args.question, args.repetitions)
    report["created_at_utc"] = stamp.isoformat()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))
    print(f"Report: {output}")
    if report.get("retrieval_results_equal") is False:
        raise SystemExit("Warm retrieval results differed from the cold results.")


if __name__ == "__main__":
    main()
