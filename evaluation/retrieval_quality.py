"""Score document retrieval over a fixed cutoff in the original chunk ranking."""

import argparse
import json
from pathlib import Path
from math import ceil
from statistics import mean, median
from time import perf_counter

from retrieval.tenant_search import TenantScopeError, lookup_tenant_invoice, search_tenant_documents
from vectorstore.chroma_experiment import FINANCIAL_BENCHMARK_COLLECTION, open_collection

from .benchmark_manifest import validate_benchmark_manifest


# The top K results are chunks. Multiple chunks may belong to the same
# document, so preserve the first occurrence of each document ID in the ranked
# list. Apply the cutoff before deduplication and compare IDs only within
# verified tenant scope.
def unique_document_ids(retrieved_chunks: list[dict]) -> list[str]:
    """Keep unique document IDs in retrieval order within a verified tenant."""
    ids = [chunk.get("document_id") for chunk in retrieved_chunks]
    if any(not isinstance(item, str) or not item.strip() for item in ids):
        raise ValueError("Every chunk must have a nonempty document_id.")
    return list(dict.fromkeys(ids))


# Compare unique retrieved documents against reviewed relevant IDs. Precision
# divides relevant hits by unique retrieved count, while recall divides hits by
# expected relevant count. Return None for an undefined denominator and retain
# missed and irrelevant IDs for diagnosis. Repeated chunks cannot inflate
# document-level recall.
def evaluate_document_retrieval(
    retrieved_document_ids: list[str], relevant_document_ids: list[str],
) -> dict:
    """Score IDs from one verified tenant after the caller applies its chunk cutoff."""
    for ids in (retrieved_document_ids, relevant_document_ids):
        if not isinstance(ids, list) or any(not isinstance(item, str) or not item.strip() for item in ids):
            raise ValueError("Document IDs must be lists of nonempty strings.")
    ranked = list(dict.fromkeys(retrieved_document_ids))
    relevant = set(relevant_document_ids)
    hits = [item for item in ranked if item in relevant]
    return {
        "ranked_document_ids": ranked,
        "relevant_documents_retrieved": len(hits),
        "relevant_retrieved": len(hits),
        "unique_documents_retrieved": len(ranked),
        "duplicate_document_occurrences": len(retrieved_document_ids) - len(ranked),
        "precision": len(hits) / len(ranked) if ranked else None,
        "total_relevant_documents": len(relevant),
        "recall": len(hits) / len(relevant) if relevant else None,
        "irrelevant_document_ids": [item for item in ranked if item not in relevant],
        "missing_relevant_document_ids": sorted(relevant.difference(hits)),
    }


# Tenant scope is an independent correctness check. Count wrong-tenant chunks
# and chunks without usable tenant metadata separately. An empty result may be
# valid; the caller separately records blocked scope violations.
def evaluate_tenant_scope(retrieved_chunks: list[dict], authorized_tenant_id: str) -> dict:
    """Count wrong and unverifiable tenant identities in returned evidence."""
    if not isinstance(authorized_tenant_id, str) or not authorized_tenant_id.strip():
        raise ValueError("An authorized tenant ID is required.")
    wrong = missing = 0
    for chunk in retrieved_chunks:
        tenant = chunk.get("tenant_id")
        if not isinstance(tenant, str) or not tenant.strip():
            missing += 1
        elif tenant != authorized_tenant_id:
            wrong += 1
    return {"wrong_tenant_chunks": wrong, "missing_tenant_chunks": missing,
            "total_returned_chunks": len(retrieved_chunks), "passed": wrong == missing == 0}


# Purpose: Execute retrieval and check tenant metadata.
# Why: Track scope violations and execution errors in evaluation.
# Input: fetch, tenant (str)
# Output: Chunks and scope report.
# Design: Measure elapsed time and handle scope and execution exceptions.
def _check_scope(fetch, tenant: str) -> tuple[list[dict], dict]:
    started = perf_counter()
    try:
        chunks = fetch()
    except TenantScopeError:
        return [], {**evaluate_tenant_scope([], tenant), "passed": False, "blocked_violation": True,
                    "retrieval_ms": (perf_counter() - started) * 1000}
    except Exception as error:
        return [], {**evaluate_tenant_scope([], tenant), "passed": None, "blocked_violation": False,
                    "execution_error_type": type(error).__name__, "retrieval_ms": (perf_counter() - started) * 1000}
    elapsed = (perf_counter() - started) * 1000
    return chunks, {**evaluate_tenant_scope(chunks, tenant), "blocked_violation": False, "retrieval_ms": elapsed}


# Purpose: Classify a retrieval case result.
# Why: Distinguish correct empty results from failures and scope violations.
# Input: ids (list[str]), relevant (list[str]), scope (dict), exact (bool)
# Output: Outcome label.
# Design: Use expected relevant IDs and the scope report.
def _outcome(ids: list[str], relevant: list[str], scope: dict, *, exact: bool = False) -> str:
    if "execution_error_type" in scope:
        return "execution_error"
    if scope["blocked_violation"]:
        return "security_blocked"
    if not scope["passed"]:
        return "security_violation"
    if set(ids).intersection(relevant):
        return "relevant_match"
    if relevant:
        return "retrieval_miss"
    if ids:
        return "irrelevant_result"
    return "no_match_success" if exact else "no_results"


# Read the manifest as the fixed ground truth, then execute its exact, semantic
# and negative isolation questions against the selected verified index. Record
# scope before quality scores, suppress scores for blocked or failed searches,
# and aggregate only defined values. Measure exact and semantic latency
# independently.
def run_pilot(manifest: dict, limit: int = 5, *, collection_name: str | None = None) -> dict:
    validate_benchmark_manifest(manifest)
    if type(limit) is not int or limit < 1:
        raise ValueError("Chunk cutoff must be a positive integer.")
    target = manifest.get("target_collection")
    if target not in (FINANCIAL_BENCHMARK_COLLECTION, "financial_benchmark_v2"):
        raise ValueError("Expected a supported financial benchmark collection.")
    from vectorstore.store_financial_benchmark import is_staging_collection, manifest_fingerprint

    name = collection_name or target
    if name != target and not is_staging_collection(name, target):
        raise ValueError("Expected the manifest collection or one of its staging collections.")
    collection = open_collection(name)
    semantic_options = {}
    if target == "financial_benchmark_v2":
        from langsmith import tracing_context
        from retrieval.semantic_search import MODEL_NAME, VECTOR_DIMENSIONS, _embedding_model

        info = collection.metadata or {}
        if (info.get("verified") is not True
                or info.get("dataset_fingerprint") != manifest_fingerprint(manifest)
                or info.get("dataset_fingerprint") != manifest.get("dataset_fingerprint")
                or info.get("embedding_model") != MODEL_NAME
                or info.get("embedding_dimensions") != VECTOR_DIMENSIONS
                or collection.count() != len(manifest["evidence"])):
            raise ValueError("The benchmark collection is not verified for this manifest and model.")
        with tracing_context(enabled=False):
            _embedding_model()
        semantic_options["collection"] = collection
    invoice_numbers = {
        (doc["tenant_id"], doc["document_id"]): doc["invoice_number"] for doc in manifest["documents"]
    }
    cases = {}
    for case in manifest["queries"]:
        tenant = case["authorized_tenant_id"]
        relevant = case["relevant_document_ids"]
        category = case["category"]
        result = {"query_id": case["query_id"], "category": category, "authorized_tenant_id": tenant,
                  "expected_document_identities": [(tenant, item) for item in relevant]}
        if category in ("exact_lookup", "tenant_isolation"):
            if category == "tenant_isolation":
                target = case["unauthorized_target"]
                key = (target["tenant_id"], target["document_id"])
            else:
                key = (tenant, relevant[0])
            invoice_number = invoice_numbers[key]
            chunk_ids = []

            # Purpose: Retrieve metadata for the case's exact invoice lookup.
            # Why: Reuse the same scope check for exact retrieval.
            # Input: No explicit arguments.
            # Output: Returned invoice metadata.
            # Design: Supply the authorized tenant and exact invoice number.
            def fetch_exact():
                response = lookup_tenant_invoice(
                    collection, authorized_tenant_id=tenant, invoice_number=invoice_number,
                )
                chunk_ids.extend(response["ids"])
                return response["metadatas"]

            rows, scope = _check_scope(fetch_exact, tenant)
            ranked = unique_document_ids([row for row in rows if row.get("tenant_id") == tenant])
            result.update(exact_document_ids=ranked, exact_leakage_count=scope["wrong_tenant_chunks"],
                          exact_pass=bool(scope["passed"]) and set(ranked) == set(relevant), exact_scope=scope,
                          exact_outcome=_outcome(ranked, relevant, scope, exact=True),
                          exact_retrieved_chunk_ids=chunk_ids,
                          exact_ranked_document_identities=[(tenant, item) for item in ranked])
            if category == "tenant_isolation":
                result["no_match_success"] = not rows and bool(scope["passed"])
        if category in ("semantic_search", "tenant_isolation"):
            chunks, scope = _check_scope(lambda: search_tenant_documents(
                case["question"], authorized_tenant_id=tenant, limit=limit, **semantic_options,
            ), tenant)
            ids = [row["document_id"] for row in chunks[:limit] if row.get("tenant_id") == tenant]
            quality = evaluate_document_retrieval(ids, relevant) if scope["passed"] else {
                "precision": None, "recall": None, "ranked_document_ids": list(dict.fromkeys(ids)),
                "irrelevant_document_ids": [item for item in dict.fromkeys(ids) if item not in relevant],
            }
            result.update(semantic_chunk_cutoff=limit, semantic_chunks_returned=len(chunks[:limit]),
                          semantic_leakage_count=scope["wrong_tenant_chunks"], semantic_scope=scope,
                          semantic_outcome=_outcome(ids, relevant, scope),
                          semantic_retrieved_chunk_ids=[row["id"] for row in chunks[:limit]],
                          semantic_ranked_document_identities=[
                              (tenant, item) for item in quality["ranked_document_ids"]
                          ],
                          semantic_quality=quality)
        cases[case["query_id"]] = result
    summary = {"evaluated_queries": len(cases)}
    for metric in ("precision", "recall"):
        values = [case.get("semantic_quality", {}).get(metric) for case in cases.values()]
        defined = [value for value in values if value is not None]
        summary[f"mean_defined_{metric}"] = mean(defined) if defined else None
        summary[f"defined_{metric}_queries"] = len(defined)
    no_matches = [case["no_match_success"] for case in cases.values() if "no_match_success" in case]
    summary["no_match_success_rate"] = mean(no_matches) if no_matches else None
    summary["tenant_security_failures"] = sum(
        any(case[key]["passed"] is False for key in ("exact_scope", "semantic_scope") if key in case)
        for case in cases.values()
    )
    exact_matches = [case["exact_pass"] for case in cases.values() if case["category"] == "exact_lookup"]
    timings = {}
    for path in ("exact", "semantic"):
        scope_key = f"{path}_scope"
        values = sorted(case[scope_key]["retrieval_ms"] for case in cases.values()
                        if scope_key in case and case[scope_key]["passed"] is True)
        if values:
            timings[path] = {"completed_attempts": len(values), "p50_ms": median(values),
                             "p95_ms": values[ceil(0.95 * len(values)) - 1]}
    return {"dataset_version": manifest["dataset_version"], "collection": name,
            "dataset_fingerprint": manifest.get("dataset_fingerprint"),
            "embedding_model": (collection.metadata or {}).get("embedding_model") if semantic_options else None,
            "exact_match_success_rate": mean(exact_matches) if exact_matches else None,
            "all_exact_success_rate": mean([case["exact_pass"] for case in cases.values() if "exact_pass" in case])
            if exact_matches or no_matches else None,
            "scope_and_execution": {
                "exposed_wrong_tenant_chunks": sum(case[key]["wrong_tenant_chunks"] for case in cases.values()
                                                  for key in ("exact_scope", "semantic_scope") if key in case),
                "blocked_scope_errors": sum(case.get(f"{path}_outcome") == "security_blocked"
                                            for case in cases.values() for path in ("exact", "semantic")),
                "execution_errors": sum(case.get(f"{path}_outcome") == "execution_error"
                                        for case in cases.values() for path in ("exact", "semantic")),
            },
            "retrieval_latency": timings,
            "metric_scope": "unique_documents_within_top_k_chunks", "cutoff_unit": "chunks",
            "k": limit, "cases": cases, "summary": summary}


# Purpose: Measure financial retrieval quality and tenant scope.
# Why: Allow the retrieval quality workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output and any requested diagnostic files.
# Design: Use the module workflow and report its result.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("datasets") / "financial_documents_v1.json")
    parser.add_argument("--collection")
    args = parser.parse_args()
    if args.output and args.output.exists():
        parser.error("Choose a new output path.")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    output = json.dumps(run_pilot(manifest, collection_name=args.collection), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            file.write(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
