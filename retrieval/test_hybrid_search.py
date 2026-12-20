import unittest
from unittest.mock import Mock, patch

from .hybrid_search import bm25_scores, search_hybrid_documents
from .tenant_search import TenantScopeError


class HybridSearchTests(unittest.TestCase):
    # Purpose: Prepare the test fixtures.
    # Why: Keep the tests independent and repeatable.
    # Input: Test instance or class from unittest.
    # Output: No return value; updates test resources.
    # Design: Run before the test scope.
    def setUp(self):
        self.collection = Mock()
        self.tenant = "company_001"
        self.metadata = [{"tenant_id": self.tenant, "document_id": doc, "source": doc + ".pdf", "page": 0}
                         for doc in ("a", "b")]
        self.collection.get.return_value = {"ids": ["a", "b"], "documents": ["software license", "office paper"],
                                            "metadatas": self.metadata}
        self.dense = [{"id": key, "text": text, "metadata": meta, "tenant_id": self.tenant,
                       "document_id": key, "source": meta["source"], "page": 0, "distance": rank}
                      for rank, (key, text, meta) in enumerate(zip(
                          ["b", "a"], ["office paper", "software license"], reversed(self.metadata), strict=True))]

    # Purpose: Check bm25 matches lexical terms.
    # Why: Detect a regression in hybrid search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_bm25_matches_lexical_terms(self):
        scores = bm25_scores("software license", ["office paper", "software license"])
        self.assertGreater(scores[1], scores[0])
        self.assertEqual(scores[0], 0)

    # Purpose: Check fusion promotes lexical match and preserves source.
    # Why: Detect a regression in hybrid search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_fusion_promotes_lexical_match_and_preserves_source(self):
        with patch("retrieval.hybrid_search.search_tenant_documents", return_value=self.dense) as dense:
            row, = search_hybrid_documents("software license", authorized_tenant_id=self.tenant,
                                           limit=1, collection=self.collection)
        self.collection.get.assert_called_once_with(where={"tenant_id": self.tenant}, include=["documents", "metadatas"])
        dense.assert_called_once_with("software license", authorized_tenant_id=self.tenant, limit=2,
                                      collection=self.collection)
        self.assertEqual(row["id"], "a")
        self.assertEqual(row["source"], "a.pdf")
        self.assertEqual(row["bm25_rank"], 1)

    # Purpose: Check missing or wrong lexical scope fails closed.
    # Why: Detect a regression in hybrid search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_missing_or_wrong_lexical_scope_fails_closed(self):
        for metadata in (None, [{}, self.metadata[1]], [{**self.metadata[0], "tenant_id": "foreign"}, self.metadata[1]]):
            with self.subTest(metadata=metadata):
                self.collection.get.return_value["metadatas"] = metadata
                with patch("retrieval.hybrid_search.search_tenant_documents") as dense, self.assertRaises(TenantScopeError):
                    search_hybrid_documents("query", authorized_tenant_id=self.tenant, collection=self.collection)
                dense.assert_not_called()

    # Purpose: Check wrong dense scope fails closed.
    # Why: Detect a regression in hybrid search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_wrong_dense_scope_fails_closed(self):
        self.dense[0]["metadata"] = {**self.dense[0]["metadata"], "tenant_id": "foreign"}
        with patch("retrieval.hybrid_search.search_tenant_documents", return_value=self.dense), self.assertRaises(TenantScopeError):
            search_hybrid_documents("query", authorized_tenant_id=self.tenant, collection=self.collection)

    # Purpose: Check empty tenant and missing authorization.
    # Why: Detect a regression in hybrid search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_empty_tenant_and_missing_authorization(self):
        with self.assertRaises(ValueError):
            search_hybrid_documents("query", authorized_tenant_id="", collection=self.collection)
        self.collection.get.assert_not_called()
        self.collection.get.return_value = {"ids": [], "documents": [], "metadatas": []}
        with patch("retrieval.hybrid_search.search_tenant_documents") as dense:
            self.assertEqual(search_hybrid_documents("query", authorized_tenant_id=self.tenant, collection=self.collection), [])
            dense.assert_not_called()
