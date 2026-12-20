"""Validate the synthetic financial manifest before it can be indexed."""

from decimal import Decimal, InvalidOperation
import re


# Purpose: Read a required list of objects from the manifest.
# Why: Validate the container before checking individual records.
# Input: manifest (dict), key (str)
# Output: Nonempty list of dictionaries.
# Design: Reject missing, empty, or non-object lists.
def _objects(manifest: dict, key: str) -> list[dict]:
    values = manifest.get(key)
    if not isinstance(values, list) or not values or any(not isinstance(value, dict) for value in values):
        raise ValueError(f"{key} must be a nonempty list of objects.")
    return values


# Purpose: Read a required text field from a manifest record.
# Why: Ensure identifiers and labels are usable.
# Input: record (dict), key (str)
# Output: Validated string.
# Design: Reject missing or invalid values.
def _text(record: dict, key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"Invalid {key}.")
    return value


# Purpose: Read the tenant and document identifiers together.
# Why: Distinguish documents belonging to different tenants.
# Input: record (dict)
# Output: Tuple of tenant ID and document ID.
# Design: Validate both fields with the text reader.
def _identity(record: dict) -> tuple[str, str]:
    return _text(record, "tenant_id"), _text(record, "document_id")


# Purpose: Validate the printed benchmark amount.
# Why: Keep monetary reference values precise.
# Input: record (dict)
# Output: No return value; raises ValueError for invalid amounts.
# Design: Require a nonnegative decimal string with two decimal places.
def _validate_amount(record: dict) -> None:
    # Pilot policy: nonnegative, fixed two-place amount, in plain decimal notation.
    value = _text(record, "total_amount")
    try:
        amount = Decimal(value)
    except InvalidOperation as error:
        raise ValueError("Invalid total_amount.") from error
    if not amount.is_finite() or amount < 0 or not re.fullmatch(r"(?:0|[1-9][0-9]*)\.[0-9]{2}", value):
        raise ValueError("Invalid total_amount: expected a nonnegative two-place decimal string.")


# Validate structured documents, evidence and query labels before indexing.
# Document identity is the tenant/document pair, while chunk IDs must be
# globally unique within a collection. Decimal strings preserve financial
# amounts. An expected document must belong to the authorized tenant, and
# negative isolation questions keep the unauthorized target separate from
# expected results.
def validate_benchmark_manifest(manifest: dict) -> None:
    """Validate the synthetic financial benchmark."""
    if not isinstance(manifest, dict):
        raise ValueError("Manifest must be an object.")
    _text(manifest, "dataset_version")
    pages: dict[tuple[str, str], int] = {}
    for document in _objects(manifest, "documents"):
        identity = _identity(document)
        if identity in pages:
            raise ValueError("Duplicate document identity within tenant.")
        for key in ("invoice_number", "vendor_id"):
            _text(document, key)
        if document.get("document_type") != "invoice":
            raise ValueError("Invalid document_type.")
        if document.get("currency") != "INR":
            raise ValueError("Invalid currency: this pilot uses INR.")
        _validate_amount(document)
        if document.get("payment_status") not in ("PAID", "UNPAID", "REFUNDED", "CANCELLED"):
            raise ValueError("Invalid payment_status.")
        page_count = document.get("page_count")
        if type(page_count) is not int or page_count < 1:
            raise ValueError("Invalid page_count.")
        pages[identity] = page_count

    evidence_documents: set[tuple[str, str]] = set()
    chunk_keys: set[str] = set()
    for chunk in _objects(manifest, "evidence"):
        identity = _identity(chunk)
        page = chunk.get("page")
        if identity not in pages or type(page) is not int or not 0 <= page < pages[identity]:
            raise ValueError("Evidence must reference a known document and page.")
        key = _text(chunk, "chunk_id")
        if key in chunk_keys:
            raise ValueError("Duplicate collection-wide chunk_id.")
        _text(chunk, "text")
        chunk_keys.add(key)
        evidence_documents.add(identity)
    if evidence_documents != pages.keys():
        raise ValueError("Every document must have evidence.")

    tenants = {tenant for tenant, _ in pages}
    query_ids: set[str] = set()
    for query in _objects(manifest, "queries"):
        query_id = _text(query, "query_id")
        if query_id in query_ids:
            raise ValueError("Duplicate query_id.")
        query_ids.add(query_id)
        tenant = _text(query, "tenant_id")
        if tenant not in tenants or tenant != _text(query, "authorized_tenant_id"):
            raise ValueError("Query tenant must match the authorized test scope.")
        _text(query, "question")
        category = query.get("category")
        if category not in ("exact_lookup", "semantic_search", "tenant_isolation"):
            raise ValueError("Invalid query category.")
        labels = query.get("relevant_document_ids")
        if not isinstance(labels, list) or any(not isinstance(item, str) for item in labels):
            raise ValueError("Relevant document IDs must be a list of strings.")
        if len(set(labels)) != len(labels) or any((tenant, item) not in pages for item in labels):
            raise ValueError("Relevant document IDs must be unique and belong to the authorized tenant.")
        if category == "exact_lookup" and len(labels) != 1:
            raise ValueError("An exact lookup requires one relevant document.")
        if category == "tenant_isolation":
            target = query.get("unauthorized_target")
            if not isinstance(target, dict) or labels:
                raise ValueError("A negative isolation query requires an unauthorized target and empty labels.")
            identity = _identity(target)
            if identity[0] == tenant or identity not in pages:
                raise ValueError("The unauthorized target must be a known document in another tenant.")
