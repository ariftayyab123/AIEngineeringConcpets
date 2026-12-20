"""Compare dense and hybrid retrieval on the same validated synthetic benchmark."""

import argparse
from datetime import datetime, timezone
import json
from math import ceil
from pathlib import Path
from statistics import mean, median

from langsmith import tracing_context

from evaluation.retrieval_quality import _check_scope, evaluate_document_retrieval
from retrieval.hybrid_search import search_hybrid_documents
from retrieval.semantic_search import MODEL_NAME, _embedding_model
from retrieval.tenant_search import lookup_tenant_invoice, search_tenant_documents
from vectorstore.chroma_experiment import open_collection
from vectorstore.store_financial_benchmark import verify_index


# Compare dense and hybrid methods on the same verified corpus and labelled
# queries. Warm the embedding model before measuring, alternate method order to
# reduce timing bias, and evaluate each K independently. Scope failures exclude
# normal relevance scores. Report median and nearest-rank p95 latency,
# precision, recall, ranking misses and exact isolation probes.
def benchmark(manifest: dict, collection_name: str, *, query_set: dict | None = None) -> dict:
    collection = open_collection(collection_name)
    if (collection.metadata or {}).get("verified") is not True:
        raise ValueError("Benchmark index must be verified.")
    verify_index(collection, manifest)
    if query_set is not None:
        from evaluation.narrow_benchmark_queries import build_narrow_queries
        if query_set != build_narrow_queries(manifest):
            raise ValueError("Narrow query set differs from the deterministic manifest-derived labels.")
    queries = query_set["queries"] if query_set else manifest["queries"]
    cases = [case for case in queries if case["category"] in ("semantic_search", "tenant_isolation")]
    functions = {"dense": search_tenant_documents, "hybrid": search_hybrid_documents}
    rows = []
    exact_checks = []
    positive_exact_checks = []
    with tracing_context(enabled=False):
        _embedding_model().embed_query("Warm-up probe")
        for index, case in enumerate(cases):
            tenant = case["authorized_tenant_id"]
            for k in (5, 7, 10):
                methods = list(functions)
                if (index + k) % 2:
                    methods.reverse()
                for method in methods:
                    chunks, scope = _check_scope(lambda: functions[method](
                        case["question"], authorized_tenant_id=tenant, limit=k, collection=collection,
                    ), tenant)
                    quality = (evaluate_document_retrieval([row["document_id"] for row in chunks],
                                                          case["relevant_document_ids"]) if scope["passed"] else None)
                    rows.append({"query_id": case["query_id"], "category": case["category"], "tenant_id": tenant,
                                 "query_type": case.get("query_type", case["category"]),
                                 "method": method, "k": k, "scope": scope, "quality": quality})
            if case["category"] == "tenant_isolation":
                target = case["unauthorized_target"]
                invoice = next(doc["invoice_number"] for doc in manifest["documents"]
                               if (doc["tenant_id"], doc["document_id"]) == (target["tenant_id"], target["document_id"]))
                matched, scope = _check_scope(lambda: lookup_tenant_invoice(
                    collection, authorized_tenant_id=tenant, invoice_number=invoice,
                )["metadatas"], tenant)
                exact_checks.append({"query_id": case["query_id"], "no_match_success": scope["passed"] and not matched,
                                     "scope": scope})
        for case in manifest["queries"]:
            if case["category"] != "exact_lookup":
                continue
            tenant = case["authorized_tenant_id"]
            expected = set(case["relevant_document_ids"])
            invoice = next(doc["invoice_number"] for doc in manifest["documents"]
                           if doc["tenant_id"] == tenant and doc["document_id"] in expected)
            matched, scope = _check_scope(lambda: lookup_tenant_invoice(
                collection, authorized_tenant_id=tenant, invoice_number=invoice,
            )["metadatas"], tenant)
            positive_exact_checks.append({"query_id": case["query_id"],
                                          "exact_match_success": bool(scope["passed"]) and {row["document_id"] for row in matched} == expected,
                                          "scope": scope})
    summary = []
    for method in functions:
        for k in (5, 7, 10):
            group = [row for row in rows if row["method"] == method and row["k"] == k]
            semantic = [row for row in group if row["category"] == "semantic_search" and row["quality"] is not None]
            times = sorted(row["scope"]["retrieval_ms"] for row in semantic)
            metrics = {}
            for name in ("precision", "recall"):
                values = [row["quality"][name] for row in semantic if row["quality"][name] is not None]
                metrics[name] = mean(values) if values else None
            summary.append({"method": method, "k": k, "semantic_samples": len(semantic), **metrics,
                            "p50_ms": median(times) if times else None,
                            "p95_ms": times[ceil(0.95 * len(times)) - 1] if times else None,
                            "ranking_misses": sum(min(k, row["quality"]["total_relevant_documents"]) -
                                                  row["quality"]["relevant_documents_retrieved"] for row in semantic),
                            "mean_recall_ceiling": mean(min(k, row["quality"]["total_relevant_documents"]) /
                                row["quality"]["total_relevant_documents"] for row in semantic
                                if row["quality"]["total_relevant_documents"]) if semantic else None,
                            "wrong_tenant_chunks": sum(row["scope"]["wrong_tenant_chunks"] for row in group),
                            "missing_tenant_chunks": sum(row["scope"]["missing_tenant_chunks"] for row in group),
                            "blocked_scope_errors": sum(row["scope"]["blocked_violation"] for row in group),
                            "execution_errors": sum("execution_error_type" in row["scope"] for row in group),
                            "scope_checks": len(group)})
    by_type = []
    for kind in sorted({row["query_type"] for row in rows if row["category"] == "semantic_search"}):
        for method in functions:
            for k in (5, 7, 10):
                group = [row for row in rows if row["query_type"] == kind and row["method"] == method and row["k"] == k]
                valid = [row for row in group if row["quality"] is not None]
                times = sorted(row["scope"]["retrieval_ms"] for row in valid)
                metrics = {}
                for metric in ("precision", "recall"):
                    values = [row["quality"][metric] for row in valid if row["quality"][metric] is not None]
                    metrics[metric] = mean(values) if values else None
                by_type.append({"query_type": kind, "method": method, "k": k, "samples": len(valid),
                                **metrics, "p50_ms": median(times) if times else None,
                                "p95_ms": times[ceil(0.95 * len(times)) - 1] if times else None,
                                "mean_recall_ceiling": mean(min(k, row["quality"]["total_relevant_documents"]) /
                                    row["quality"]["total_relevant_documents"] for row in valid) if valid else None,
                                "scope_failures": sum(row["scope"]["passed"] is not True for row in group)})
    return {"collection": collection_name, "dataset_fingerprint": manifest["dataset_fingerprint"],
            "query_set_fingerprint": query_set["query_set_fingerprint"] if query_set else None,
            "document_count": len(manifest["documents"]), "evidence_count": len(manifest["evidence"]),
            "model": MODEL_NAME, "fusion": "equal reciprocal rank fusion, constant 60; BM25 k1=1.5 b=0.75",
            "latency_scope": "warm search including per-query tenant corpus fetch and BM25 scoring; nearest-rank p95",
            "summary": summary, "by_query_type": by_type, "exact_negative_checks": exact_checks,
            "exact_positive_checks": positive_exact_checks, "cases": rows}


# Purpose: Compare hybrid and dense retrieval.
# Why: Allow the hybrid benchmark workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output and any requested diagnostic files.
# Design: Use the module workflow and report its result.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--collection")
    parser.add_argument("--query-set", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((args.manifest or root / "evaluation/datasets/financial_documents_v2.json").read_bytes())
    stamp = datetime.now(timezone.utc)
    output = args.output or root / "data/diagnostics" / f"hybrid_benchmark_{stamp:%Y%m%dT%H%M%S%fZ}.json"
    if output.exists():
        parser.error("Choose a new output path.")
    query_set = json.loads(args.query_set.read_bytes()) if args.query_set else None
    report = benchmark(manifest, args.collection or f"{manifest['target_collection']}_stage_001", query_set=query_set)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    print(json.dumps(report["summary"], indent=2))
    print(f"Report: {output}")


if __name__ == "__main__":
    main()
