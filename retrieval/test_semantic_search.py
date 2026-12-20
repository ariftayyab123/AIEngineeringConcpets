from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

from langsmith import Client, tracing_context

from embeddings.embedding_experiment import VECTOR_DIMENSIONS

from .semantic_search import search_invoice_chunks


class SemanticSearchTests(unittest.TestCase):
    # Purpose: Prepare the test fixtures.
    # Why: Keep the tests independent and repeatable.
    # Input: Test instance or class from unittest.
    # Output: No return value; updates test resources.
    # Design: Run before the test scope.
    def setUp(self) -> None:
        self.collection = Mock()
        self.collection.count.return_value = 12
        self.metadata = {
            "source": "sample.pdf", "page": 1, "start_index": 617,
            "ocr_raw_text": "UNPAID", "ocr_status_terms": "UNPAID",
            "ocr_engine": "RapidOCR", "ocr_image_sha256": "image hash",
            "document_sha256": "document hash",
        }
        self.response = {
            "ids": [["sample-p1-c2"]], "documents": [["OCR observation: UNPAID"]],
            "metadatas": [[deepcopy(self.metadata)]], "distances": [[0.25]],
        }
        self.collection.query.return_value = self.response
        model_patch = patch("retrieval.semantic_search._embedding_model")
        self.addCleanup(model_patch.stop)
        self.model_factory = model_patch.start()
        self.model = self.model_factory.return_value
        self.model.embed_query.return_value = [0.1] * VECTOR_DIMENSIONS
        opener_patch = patch("retrieval.semantic_search.open_invoice_collection", return_value=self.collection)
        self.addCleanup(opener_patch.stop)
        self.open_baseline = opener_patch.start()

    # Purpose: Check agent default still opens original collection.
    # Why: Detect a regression in semantic search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_agent_default_still_opens_original_collection(self) -> None:
        results = search_invoice_chunks("membership charge")
        self.open_baseline.assert_called_once_with()
        self.assertEqual(results[0]["id"], "sample-p1-c2")

    # Purpose: Check tracing preserves ranked evidence.
    # Why: Detect a regression in semantic search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_tracing_preserves_ranked_evidence(self) -> None:
        with tracing_context(enabled=False):
            baseline = search_invoice_chunks("membership charge")
        with tracing_context(enabled="local", client=Mock(spec=Client)):
            traced = search_invoice_chunks("membership charge")
        self.assertEqual(traced, baseline)

    # Purpose: Check tracing does not repeat model or database work.
    # Why: Detect a regression in semantic search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_tracing_does_not_repeat_model_or_database_work(self) -> None:
        with tracing_context(enabled="local", client=Mock(spec=Client)):
            search_invoice_chunks("membership charge")
        self.model_factory.assert_called_once_with()
        self.model.embed_query.assert_called_once_with("membership charge")
        self.collection.query.assert_called_once()

    # Purpose: Check explicit collection preserves ocr metadata and query.
    # Why: Detect a regression in semantic search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_explicit_collection_preserves_ocr_metadata_and_query(self) -> None:
        results = search_invoice_chunks("  Which page is UNPAID?  ", collection=self.collection)
        self.open_baseline.assert_not_called()
        self.model.embed_query.assert_called_once_with("Which page is UNPAID?")
        self.collection.query.assert_called_once_with(
            query_embeddings=[[0.1] * VECTOR_DIMENSIONS], n_results=3,
            include=["documents", "metadatas", "distances"],
        )
        self.assertEqual(results[0]["metadata"], self.metadata)
        results[0]["metadata"]["ocr_raw_text"] = "changed copy"
        self.assertEqual(self.response["metadatas"][0][0]["ocr_raw_text"], "UNPAID")

    # Purpose: Check limit is capped to existing records.
    # Why: Detect a regression in semantic search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_limit_is_capped_to_existing_records(self) -> None:
        search_invoice_chunks("paid", limit=10000, collection=self.collection)
        self.assertEqual(self.collection.query.call_args.kwargs["n_results"], 12)

    # Purpose: Check invalid input stops before embedding or query.
    # Why: Detect a regression in semantic search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_invalid_input_stops_before_embedding_or_query(self) -> None:
        for question, limit in ((" ", 3), ("paid", 0), ("paid", True), ("paid", 1.5)):
            with self.subTest(question=question, limit=limit):
                with self.assertRaises(ValueError):
                    search_invoice_chunks(question, limit=limit, collection=self.collection)
        self.model_factory.assert_not_called()
        self.collection.query.assert_not_called()

    # Purpose: Check empty collection and empty query results.
    # Why: Detect a regression in semantic search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_empty_collection_and_empty_query_results(self) -> None:
        self.collection.count.return_value = 0
        self.assertEqual(search_invoice_chunks("paid", collection=self.collection), [])
        self.model_factory.assert_not_called()
        self.collection.count.return_value = 12
        self.collection.query.return_value = {"ids": [[]]}
        self.assertEqual(search_invoice_chunks("paid", collection=self.collection), [])

    # Purpose: Check bad query vectors are rejected.
    # Why: Detect a regression in semantic search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_bad_query_vectors_are_rejected(self) -> None:
        for vector in ([0.1] * 383, [float("nan")] * 384, [float("inf")] * 384):
            with self.subTest(length=len(vector)):
                self.model.embed_query.return_value = vector
                with self.assertRaisesRegex(ValueError, "384 finite"):
                    search_invoice_chunks("paid", collection=self.collection)
        self.collection.query.assert_not_called()

    # Purpose: Check invalid retrieved evidence is rejected.
    # Why: Detect a regression in semantic search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_invalid_retrieved_evidence_is_rejected(self) -> None:
        for key, value in (
            ("documents", [[""]]), ("metadatas", [[None]]),
            ("metadatas", [[{**self.metadata, "source": " "}]]),
            ("metadatas", [[{**self.metadata, "page": -1}]]),
            ("distances", [[float("nan")]]), ("distances", [[True]]),
        ):
            with self.subTest(key=key, value=value):
                self.collection.query.return_value = {**self.response, key: value}
                with self.assertRaises(ValueError):
                    search_invoice_chunks("paid", collection=self.collection)


if __name__ == "__main__":
    unittest.main()
