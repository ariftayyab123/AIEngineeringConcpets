"""Tenant-scoped BM25 and dense retrieval combined with reciprocal rank fusion."""

from collections import Counter
from math import log1p
import re

from chromadb import Collection

from retrieval.tenant_search import (
    TenantScopeError, _require_text, _validate_scope, search_tenant_documents,
)
from vectorstore.chroma_experiment import FINANCIAL_BENCHMARK_COLLECTION, open_collection


# BM25 compares lexical terms rather than embedding vectors. Lowercase ASCII
# alphanumeric sequences become tokens; punctuation acts as a separator. For
# example INV-2026-017 becomes inv, 2026, 017. This simple tokenizer loses
# currency symbols and decimal boundaries, which matters for financial queries.
def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


# BM25 ranks documents using lexical term frequency, inverse document frequency
# and length normalization. Input is one query and the authorized document
# corpus; output is one score per document in the original order. k1 controls
# saturation of repeated terms, while b controls the effect of document length.
# Empty or tokenless documents produce zero scores. Higher BM25 scores indicate
# stronger lexical matches.
def bm25_scores(question: str, documents: list[str], *, k1: float = 1.5, b: float = 0.75) -> list[float]:
    """BM25 with positive inverse document frequency over the scoped corpus."""
    # Counter maps each token to its frequency in that document. For example,
    # 'software software subscription' gives software=2 and subscription=1. A
    # missing token is looked up as zero.
    counts = [Counter(_tokens(document)) for document in documents]
    # Sum frequencies, not distinct dictionary keys. Repeated tokens count
    # towards document length. The mean length below is the reference point for
    # normalizing short and long passages.
    lengths = [sum(count.values()) for count in counts]
    average = sum(lengths) / len(lengths) if lengths else 0
    scores = [0.0] * len(counts)
    if not average:
        return scores
    # Deduplicate the query words so the same query term contributes only once
    # in this implementation. Each distinct term is evaluated against every
    # document.
    for term in set(_tokens(question)):
        # Document frequency counts documents containing the term, regardless
        # of repetition. Python sums True as 1 and False as 0. Rare terms
        # receive higher inverse document frequency; log1p computes ln(1+x) and
        # the added 0.5 smooths the ratio.
        df = sum(term in count for count in counts)
        idf = log1p((len(counts) - df + 0.5) / (df + 0.5))
        for i, count in enumerate(counts):
            # Term frequency is the number of occurrences in this one document.
            # The denominator combines saturation (k1) and relative document
            # length (b). At b=0 length is ignored, at b=1 the full length
            # ratio is used. Repeating a word indefinitely gives diminishing
            # returns.
            frequency = count[term]
            denominator = frequency + k1 * (1 - b + b * lengths[i] / average)
            # Multiply the normalized term frequency by IDF and accumulate
            # across query terms. Missing terms contribute zero. The array
            # indices still correspond to the original document order.
            scores[i] += idf * frequency * (k1 + 1) / denominator
    return scores


# Dense retrieval ranks semantic similarity while BM25 ranks lexical matches.
# Fetch only the authorized tenant's corpus and validate it before scoring;
# independently validate dense evidence before fusion. Reciprocal Rank Fusion
# uses each method's rank rather than comparing incompatible raw score scales.
# The result preserves original source metadata plus both ranks and the fusion
# score. This prototype scores the entire scoped corpus per request, which adds
# latency as tenant document count grows.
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
    # Lexical scoring must use only the caller's authorized corpus, including
    # its IDF statistics. Verify all returned tenant identities before
    # processing text.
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
    # Keep only positive lexical matches and order strongest first. The ID is a
    # deterministic tie-breaker.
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
    # Convert both methods to one-based ranks. BM25 scores and vector distances
    # have different scales, so fusion combines rank contributions. For example
    # first place contributes 1/(60+1). The constant reduces sensitivity to
    # small changes in rank.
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
    # Higher fused score is more relevant. Dense rank breaks ties, and the
    # cutoff applies to ranked chunks after fusion.
    return sorted(fused, key=lambda row: (-row["hybrid_score"], row["dense_rank"]))[:limit]
