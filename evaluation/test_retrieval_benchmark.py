import unittest
from unittest.mock import Mock, patch

from retrieval.semantic_search import VECTOR_DIMENSIONS, _embedding_model

from .retrieval_benchmark import benchmark_retrieval


class RetrievalBenchmarkTests(unittest.TestCase):
    # Purpose: Prepare the test fixtures.
    # Why: Keep the tests independent and repeatable.
    # Input: Test instance or class from unittest.
    # Output: No return value; updates test resources.
    # Design: Run before the test scope.
    def setUp(self):
        _embedding_model.cache_clear()
        self.addCleanup(_embedding_model.cache_clear)
        self.collection = Mock(name="collection")
        self.collection.name = "invoice_chunks"
        self.collection.count.return_value = 1
        self.response = {
            "ids": [["invoice-p0-c0"]],
            "documents": [["Synthetic membership charge USD $37.50"]],
            "metadatas": [[{"source": "sample.pdf", "page": 0}]],
            "distances": [[0.25]],
        }
        self.collection.query.return_value = self.response
        self.collection.get.return_value = {"ids": ["invoice-p0-c0"], "documents": self.response["documents"][0]}
        self.model = Mock()
        self.model.embed_query.return_value = [0.1] * VECTOR_DIMENSIONS
        opener = patch("evaluation.retrieval_benchmark.open_invoice_collection", return_value=self.collection)
        factory = patch("retrieval.semantic_search.HuggingFaceEmbeddings", return_value=self.model)
        self.open = opener.start()
        self.factory = factory.start()
        self.addCleanup(opener.stop)
        self.addCleanup(factory.stop)

    # Purpose: Check one cold construction and five cache hits.
    # Why: Detect a regression in retrieval benchmark.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_B01_B02_one_cold_construction_and_five_cache_hits(self):
        report = benchmark_retrieval("Membership charge")
        self.open.assert_called_once_with()
        self.factory.assert_called_once()
        self.assertEqual(report["cache_misses"], 1)
        self.assertEqual(report["cache_hits"], 5)
        self.assertEqual(self.model.embed_query.call_count, 6)
        self.assertEqual(self.collection.query.call_count, 6)

    # Purpose: Check compares evidence even when ids match.
    # Why: Detect a regression in retrieval benchmark.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_B03_compares_evidence_even_when_ids_match(self):
        report = benchmark_retrieval("Membership charge", repetitions=1)
        self.assertTrue(report["retrieval_results_equal"])
        self.assertEqual(report["cold_chunk_ids"], ["invoice-p0-c0"])
        _embedding_model.cache_clear()
        self.collection.query.side_effect = [
            self.response, {**self.response, "documents": [["Different evidence"]]},
        ]
        report = benchmark_retrieval("Membership charge", repetitions=1)
        self.assertFalse(report["retrieval_results_equal"])

    # Purpose: Check timing and median.
    # Why: Detect a regression in retrieval benchmark.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_B04_timing_and_median(self):
        readings = [0, 0.125, 0, 2, 3, 3.25, 4, 4, 5, 5.125]
        with patch("evaluation.retrieval_benchmark.perf_counter", side_effect=readings):
            report = benchmark_retrieval("Membership charge", repetitions=3)
        self.assertEqual(report["cold_duration_ms"], 2000)
        self.assertEqual(report["warm_durations_ms"], [250, 0, 125])
        self.assertEqual(report["median_warm_ms"], 125)

    # Purpose: Check empty collection skips embedding.
    # Why: Detect a regression in retrieval benchmark.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_B05_empty_collection_skips_embedding(self):
        self.collection.count.return_value = 0
        self.collection.get.return_value = {"ids": [], "documents": []}
        report = benchmark_retrieval("Membership charge")
        self.factory.assert_not_called()
        self.collection.query.assert_not_called()
        self.assertEqual((report["cache_hits"], report["cache_misses"]), (0, 0))
        self.assertEqual(report["cold_chunk_ids"], [])

    # Purpose: Check rejects existing cache without clearing it.
    # Why: Detect a regression in retrieval benchmark.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_rejects_existing_cache_without_clearing_it(self):
        _embedding_model()
        with self.assertRaisesRegex(RuntimeError, "fresh process"):
            benchmark_retrieval("Membership charge")
        self.assertEqual(_embedding_model.cache_info().currsize, 1)
        self.collection.query.assert_not_called()
