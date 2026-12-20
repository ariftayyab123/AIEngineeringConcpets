"""Tenant-scoped BM25 and dense retrieval combined with reciprocal rank fusion."""

from collections import Counter
from math import log1p
import re

from chromadb import Collection

from retrieval.tenant_search import (
    TenantScopeError, _require_text, _validate_scope, search_tenant_documents,
)
from vectorstore.chroma_experiment import FINANCIAL_BENCHMARK_COLLECTION, open_collection


# Purpose: Convert text to lowercase alphanumeric tokens.
# Why: Use consistent terms for lexical matching.
# Input: text (str)
# Output: List of tokens.
# Design: Use a regular expression to omit punctuation.
def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


# Purpose: Compute BM25 scores over the scoped corpus.
# Why: Rank matching terms by frequency and rarity.
# Input: question (str), documents (list[str]), k1 (float), b (float)
# Output: One score per document.
# Design: Normalize by document length; return zero scores for an empty corpus.
def bm25_scores(question: str, documents: list[str], *, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """BM25 with positive inverse document frequency over the scoped corpus."""
    counts = [Counter(_tokens(document)) for document in documents]
    lengths = [sum(count.values()) for count in counts]
    average = sum(lengths) / len(lengths) if lengths else 0
    scores = [0.0] * len(counts)
    if not average:
        return scores
    for term in set(_tokens(question)):
        df = sum(term in count for count in counts)
        idf = log1p((len(counts) - df + 0.5) / (df + 0.5))
        for i, count in enumerate(counts):
            frequency = count[term]
            denominator = frequency + k1 * (1 - b + b * lengths[i] / average)
            scores[i] += idf * frequency * (k1 + 1) / denominator
    return scores


# Purpose: Combine tenant-local lexical and vector rankings.
# Why: Retrieve exact terms and related meanings.
# Input: question (str), authorized_tenant_id (str), limit (int), collection (Collection | None)
# Output: Ranked chunk dictionaries.
# Design: Verify both scopes and evidence before reciprocal rank fusion.
def search_hybrid_documents(
    question: str, *, authorized_tenant_id: str, limit: int = 5,
    collection: Collection | None = None,
) -> list[dict]:
    """Fuse tenant-local BM25 and dense rankings, returning verified chunk evidence."""
    _require_text(authorized_tenant_id, "authorized_tenant_id")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must contain text.")
    if type(limit) is not int or limit < 1:
        raise ValueError("Limit must be a positive integer.")
    if collection is None:
        collection = open_collection(FINANCIAL_BENCHMARK_COLLECTION)
    scoped = collection.get(where={"tenant_id": authorized_tenant_id}, include=["documents", "metadatas"])
    ids, documents, metadata = scoped["ids"], scoped["documents"], scoped["metadatas"]
    _validate_scope(ids, metadata, authorized_tenant_id)
    if not ids:
        return []
    if documents is None or len(documents) != len(ids) or len(set(ids)) != len(ids):
        raise ValueError("Incomplete or duplicate lexical evidence.")
    if any(not isinstance(document, str) or not document.strip() for document in documents):
        raise ValueError("Lexical evidence must contain text.")
    corpus = dict(zip(ids, zip(documents, metadata, strict=True), strict=True))
    scores = bm25_scores(question, documents)
    lexical = sorted((i for i, score in enumerate(scores) if score > 0),
                     key=lambda i: (-scores[i], ids[i]))
    dense = search_tenant_documents(question, authorized_tenant_id=authorized_tenant_id,
                                    limit=len(ids), collection=collection)
    _validate_scope([row["id"] for row in dense], [row.get("metadata") for row in dense], authorized_tenant_id)
    if any(row["id"] not in corpus or row["tenant_id"] != authorized_tenant_id for row in dense):
        raise TenantScopeError("Dense result is outside the verified lexical corpus.")
    by_id = {row["id"]: row for row in dense}
    if len(by_id) != len(ids) or len(dense) != len(ids):
        raise ValueError("Dense and lexical corpus sizes differ.")
    for row in dense:
        if (row["text"], row["metadata"]) != corpus[row["id"]]:
            raise ValueError("Dense and lexical evidence disagree.")
    dense_rank = {row["id"]: rank for rank, row in enumerate(dense, 1)}
    lexical_rank = {ids[i]: rank for rank, i in enumerate(lexical, 1)}
    fused = []
    for row in dense:
        key = row["id"]
        score = 1 / (60 + dense_rank[key])
        if key in lexical_rank:
            score += 1 / (60 + lexical_rank[key])
        fused.append({**row, "hybrid_score": score, "dense_rank": dense_rank[key],
                      "bm25_rank": lexical_rank.get(key)})
    return sorted(fused, key=lambda row: (-row["hybrid_score"], row["dense_rank"]))[:limit]
