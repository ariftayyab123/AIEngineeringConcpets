"""Generate deterministic financial predicate questions against a fixed manifest."""

from decimal import Decimal
from hashlib import sha256
import json

from .benchmark_manifest import validate_benchmark_manifest


# Derive narrower questions from existing structured invoice records. Decimal
# comparison defines amount ranges and exact matches, and tenant ownership
# determines which IDs can be relevant. Preserve the original index fingerprint
# and assign a separate fingerprint to this query set.
def build_narrow_queries(manifest: dict) -> dict:
    validate_benchmark_manifest(manifest)
    cases = []
    tenants = sorted({doc["tenant_id"] for doc in manifest["documents"]})
    lower, upper = Decimal("1000.00"), Decimal("2999.99")
    for i, tenant in enumerate(tenants):
        own = [doc for doc in manifest["documents"] if doc["tenant_id"] == tenant]
        vendor = f"vendor_{i % 4 + 1:03d}"
        status = ("PAID", "UNPAID", "REFUNDED", "CANCELLED")[i % 4]
        target = Decimal(own[0]["total_amount"])
        in_band = lambda doc: lower <= Decimal(doc["total_amount"]) <= upper
        for kind, predicate, question in (
            ("vendor", lambda doc: doc["vendor_id"] == vendor and in_band(doc),
             f"Find invoices from {vendor} with total amount between INR {lower} and INR {upper}, inclusive."),
            ("payment_status", lambda doc: doc["payment_status"] == status and in_band(doc),
             f"Find invoices with payment status {status} and total amount between INR {lower} and INR {upper}, inclusive."),
            ("invoice_amount", lambda doc: Decimal(doc["total_amount"]) == target,
             f"Find invoices with exact total amount INR {target}."),
        ):
            labels = [doc["document_id"] for doc in own if predicate(doc)]
            if not labels:
                raise ValueError(f"No relevant documents for {tenant} {kind}.")
            cases.append({"query_id": f"N{len(cases) + 1:03d}", "category": "semantic_search",
                          "query_type": kind, "tenant_id": tenant, "authorized_tenant_id": tenant,
                          "question": question, "relevant_document_ids": labels})
    cases.extend({**case, "query_type": "isolation"} for case in manifest["queries"]
                 if case["category"] == "tenant_isolation")
    validate_benchmark_manifest({**manifest, "queries": cases})
    result = {"query_set_version": "narrow_v1", "dataset_fingerprint": manifest["dataset_fingerprint"], "queries": cases}
    result["query_set_fingerprint"] = "sha256:" + sha256(
        json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    return result
