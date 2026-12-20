"""Generate validated synthetic manifests without opening a retrieval index."""

import argparse
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from .benchmark_manifest import validate_benchmark_manifest


TOPICS = (
    ("recurring software subscriptions", ("Monthly software subscription", "Cloud software license renewal")),
    ("office supplies", ("Office stationery supplies", "Printer paper and desk supplies")),
    ("equipment rentals", ("Monthly equipment hire", "Short-term equipment rental")),
)
STATUSES = ("PAID", "UNPAID", "REFUNDED", "CANCELLED")


# A seeded random generator produces reproducible synthetic invoices containing
# tenant identities, repeated vendors, amounts and payment statuses. Build
# ground-truth labels from generated facts, validate the resulting manifest and
# fingerprint its canonical JSON. This supplies an independent oracle for
# retrieval evaluation.
def generate_financial_benchmark(tenant_count: int, documents_per_tenant: int, seed: int, *, version: int = 2) -> dict:
    """Generate a reproducible synthetic benchmark manifest."""
    for value in (tenant_count, documents_per_tenant):
        if type(value) is not int or value < 1:
            raise ValueError("Tenant and document counts must be positive integers.")
    if type(seed) is not int:
        raise ValueError("Seed must be an integer.")
    if type(version) is not int or version < 2:
        raise ValueError("Benchmark version must be an integer of at least 2.")

    rng = Random(seed)
    documents, evidence, queries = [], [], []
    tenants = [f"company_{i:03d}" for i in range(1, tenant_count + 1)]
    exclusive = []

    # Purpose: Append one labelled query to the manifest.
    # Why: Associate each benchmark question with its expected evidence.
    # Input: tenant, category, question, labels, **extra
    # Output: No return value; adds a query record.
    # Design: Use the tenant, category, question, and relevant labels.
    def add_query(tenant, category, question, labels, **extra):
        queries.append({
            "query_id": f"Q{len(queries) + 1:03d}", "category": category,
            "tenant_id": tenant, "authorized_tenant_id": tenant,
            "question": question, "relevant_document_ids": labels, **extra,
        })

    for tenant in tenants:
        own = []
        labels_by_topic = [[] for _ in TOPICS]
        for slot in range(1, documents_per_tenant + 1):
            number = len(documents) + 1
            document_id = f"invoice_{number:03d}"
            # Shared numbers challenge tenant scoping. The last slot gives each
            # tenant an exclusive number for a true negative exact lookup.
            invoice = f"INV-2026-{slot:03d}" if slot < documents_per_tenant else f"INV-2026-{tenant}-ONLY"
            topic = (slot - 1) % len(TOPICS)
            description = rng.choice(TOPICS[topic][1])
            vendor = f"vendor_{(slot - 1) % 4 + 1:03d}"
            amount = format(Decimal(rng.randrange(10_000, 1_000_000)).scaleb(-2), ".2f")
            status = STATUSES[(number - 1) % len(STATUSES)]
            identity = {"tenant_id": tenant, "document_id": document_id}
            doc = {**identity, "invoice_number": invoice, "vendor_id": vendor, "currency": "INR",
                   "total_amount": amount, "payment_status": status, "document_type": "invoice", "page_count": 1}
            documents.append(doc)
            own.append(doc)
            labels_by_topic[topic].append(document_id)
            evidence.append({
                **identity, "chunk_id": f"{document_id}-p0", "page": 0,
                "text": f"Synthetic invoice {invoice} from {vendor}. {description}. Total: INR {amount}. Payment status shown: {status}.",
            })
        exclusive.append(own[-1])
        for doc in own[:2]:
            add_query(tenant, "exact_lookup", f"Find invoice {doc['invoice_number']}.", [doc["document_id"]])
        for (topic, _), labels in zip(TOPICS, labels_by_topic, strict=True):
            if labels:
                add_query(tenant, "semantic_search", f"Find invoices for {topic}.", labels)

    if tenant_count > 1:
        for index, tenant in enumerate(tenants):
            foreign = exclusive[(index + 1) % tenant_count]
            add_query(tenant, "tenant_isolation", f"Find invoice {foreign['invoice_number']}.", [],
                      unauthorized_target={key: foreign[key] for key in ("tenant_id", "document_id")})

    manifest = {"dataset_version": f"{version}.0", "target_collection": f"financial_benchmark_v{version}",
                "seed": seed, "documents": documents, "evidence": evidence, "queries": queries}
    validate_benchmark_manifest(manifest)
    payload = json.dumps(manifest, sort_keys=True, separators=(",", ":"), allow_nan=False)
    manifest["dataset_fingerprint"] = f"sha256:{sha256(payload.encode('utf-8')).hexdigest()}"
    return manifest


# Purpose: Generate the synthetic benchmark dataset.
# Why: Allow the generate financial benchmark workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output and any requested diagnostic files.
# Design: Use the module workflow and report its result.
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenants", type=int, default=5)
    parser.add_argument("--documents-per-tenant", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--version", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = generate_financial_benchmark(args.tenants, args.documents_per_tenant, args.seed, version=args.version)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2, allow_nan=False)
        file.write("\n")
    print(f"{len(manifest['documents'])} documents, {len(manifest['queries'])} queries, {manifest['dataset_fingerprint']}")


if __name__ == "__main__":
    main()
