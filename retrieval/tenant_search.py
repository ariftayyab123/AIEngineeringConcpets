"""Search within a tenant supplied by trusted authorization."""

from chromadb import Collection
from chromadb.api.types import GetResult, Metadata
from langsmith import tracing_context

from retrieval.semantic_search import _parse_chunks, _query_collection, _query_vector
from vectorstore.chroma_experiment import FINANCIAL_BENCHMARK_COLLECTION, open_collection


class TenantScopeError(PermissionError):
    """The backend returned evidence outside the authorized tenant."""


# Purpose: Validate a required identifier.
# Why: Prevent ambiguous retrieval filters.
# Input: value (str), field (str)
# Output: No value; raises if invalid.
# Design: Reject empty or nonstring values and surrounding whitespace.
def _require_text(value: str, field: str) -> None:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{field} must be a nonempty string without surrounding whitespace.")


# Purpose: Check tenant metadata on every result.
# Why: Prevent exposure of another tenant's evidence.
# Input: ids (list[str]), metadata (list[Metadata | None] | None), tenant (str)
# Output: No value; raises TenantScopeError on failure.
# Design: Require metadata for every ID and the authorized tenant.
def _validate_scope(ids: list[str], metadata: list[Metadata | None] | None, tenant: str) -> None:
    if metadata is None or len(metadata) != len(ids):
        raise TenantScopeError("Lookup returned evidence without verifiable tenant metadata.")
    for item in metadata:
        if not isinstance(item, dict) or item.get("tenant_id") != tenant:
            raise TenantScopeError("Lookup returned evidence outside the authorized tenant.")


# Purpose: Search one authorized tenant by vector similarity.
# Why: Restrict evidence to the authorized scope.
# Input: question (str), authorized_tenant_id (str), limit (int), collection (Collection | None)
# Output: Scoped chunk records.
# Design: Apply tenant filter and verify returned metadata.
def search_tenant_documents(
    question: str, *, authorized_tenant_id: str, limit: int = 5, collection: Collection | None = None,
) -> list[dict]:
    """Return evidence from one verified tenant using semantic similarity."""
    _require_text(authorized_tenant_id, "authorized_tenant_id")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must contain text.")
    if type(limit) is not int or limit < 1:
        raise ValueError("Limit must be a positive integer.")
    if collection is None:
        collection = open_collection(FINANCIAL_BENCHMARK_COLLECTION)
    count = collection.count()
    if count == 0:
        return []
    with tracing_context(enabled=False):
        result = _query_collection(
            collection, _query_vector(question.strip()), min(limit, count),
            where={"tenant_id": authorized_tenant_id},
        )
    ids = result["ids"]
    metadata = result.get("metadatas")
    if not ids and not metadata:
        return []
    if len(ids) != 1:
        raise TenantScopeError("Expected exactly one result batch for tenant verification.")
    if not ids[0] and (not metadata or metadata == [[]]):
        return []
    if metadata is None or len(metadata) != 1:
        raise TenantScopeError("Lookup returned evidence without verifiable tenant metadata.")
    _validate_scope(ids[0], metadata[0], authorized_tenant_id)
    evidence = []
    for chunk in _parse_chunks(result):
        document = chunk["metadata"]
        document_id = document.get("document_id")
        if not isinstance(document_id, str) or not document_id.strip():
            raise ValueError("Invoice evidence is missing its document_id.")
        evidence.append({**chunk, "tenant_id": authorized_tenant_id, "document_id": document_id})
    return evidence


# Purpose: Find invoice chunks by exact tenant and invoice number.
# Why: Prevent wrong-tenant or wrong-invoice matches.
# Input: collection (Collection), authorized_tenant_id (str), invoice_number (str)
# Output: Chroma get response.
# Design: Verify tenant and invoice identity in the results.
def lookup_tenant_invoice(
    collection: Collection, *, authorized_tenant_id: str, invoice_number: str,
) -> GetResult:
    """Find invoice chunks using exact metadata equality and verify their scope."""
    _require_text(authorized_tenant_id, "authorized_tenant_id")
    _require_text(invoice_number, "invoice_number")

    result = collection.get(
        where={"$and": [{"tenant_id": authorized_tenant_id}, {"invoice_number": invoice_number}]},
        include=["documents", "metadatas"],
    )
    metadata = result.get("metadatas")
    _validate_scope(result["ids"], metadata, authorized_tenant_id)
    for item in metadata:
        if item.get("invoice_number") != invoice_number:
            raise ValueError("Invoice lookup returned evidence for a different invoice number.")
    return result
