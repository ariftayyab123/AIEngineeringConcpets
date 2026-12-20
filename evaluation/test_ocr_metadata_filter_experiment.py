from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import unittest
from unittest.mock import Mock, patch

from . import ocr_metadata_filter_experiment as experiment


class ExactOcrStatusTests(unittest.TestCase):
    # Purpose: Prepare the test fixtures.
    # Why: Keep the tests independent and repeatable.
    # Input: Test instance or class from unittest.
    # Output: No return value; updates test resources.
    # Design: Run before the test scope.
    def setUp(self) -> None:
        self.collection = Mock()
        self.metadata = {"source": "sample.pdf", "page": 0, "ocr_status_terms": "PAID", "ocr_raw_text": "PAID"}
        self.response = {
            "ids": ["sample-p0-c2", "sample-p0-c0", "sample-p0-c1"],
            "documents": ["OCR observation: PAID", "native invoice text", "native membership text"],
            "metadatas": [deepcopy(self.metadata) for _ in range(3)],
        }
        self.collection.get.return_value = self.response

    # Purpose: Check exact filter preserves all page chunks without a vector query.
    # Why: Detect a regression in ocr metadata filter experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_exact_filter_preserves_all_page_chunks_without_a_vector_query(self) -> None:
        with patch.object(experiment, "search_invoice_chunks") as semantic:
            matches = experiment.get_chunks_by_ocr_status(self.collection, "PAID")
        self.collection.get.assert_called_once_with(
            where={"ocr_status_terms": {"$eq": "PAID"}}, include=["documents", "metadatas"],
        )
        semantic.assert_not_called()
        self.collection.query.assert_not_called()
        self.assertEqual([match["id"] for match in matches], ["sample-p0-c0", "sample-p0-c1", "sample-p0-c2"])
        self.assertEqual(len(matches), 3)
        self.assertTrue(all("distance" not in match for match in matches))
        matches[0]["metadata"]["ocr_raw_text"] = "changed copy"
        self.assertEqual(self.response["metadatas"][1]["ocr_raw_text"], "PAID")

    # Purpose: Check all four statuses use equality.
    # Why: Detect a regression in ocr metadata filter experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_all_four_statuses_use_equality(self) -> None:
        for status in experiment.STATUS_QUESTIONS:
            with self.subTest(status=status):
                self.collection.get.return_value = {
                    "ids": ["one"], "documents": [status],
                    "metadatas": [{**self.metadata, "ocr_status_terms": status, "ocr_raw_text": status}],
                }
                matches = experiment.get_chunks_by_ocr_status(self.collection, status)
                self.assertEqual(matches[0]["metadata"]["ocr_status_terms"], status)
                self.assertEqual(self.collection.get.call_args.kwargs["where"], {"ocr_status_terms": {"$eq": status}})

    # Purpose: Check paid rejects unpaid metadata.
    # Why: Detect a regression in ocr metadata filter experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_paid_rejects_unpaid_metadata(self) -> None:
        self.collection.get.return_value = {
            "ids": ["unpaid"], "documents": ["UNPAID"],
            "metadatas": [{**self.metadata, "ocr_status_terms": "UNPAID"}],
        }
        with self.assertRaisesRegex(ValueError, "does not equal requested status PAID"):
            experiment.get_chunks_by_ocr_status(self.collection, "PAID")

    # Purpose: Check invalid status and empty results.
    # Why: Detect a regression in ocr metadata filter experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_invalid_status_and_empty_results(self) -> None:
        for status in (None, True, "", "paid", "PAID UNPAID", "UNKNOWN"):
            with self.subTest(status=status):
                with self.assertRaises(ValueError):
                    experiment.get_chunks_by_ocr_status(self.collection, status)
        self.collection.get.assert_not_called()
        self.collection.get.return_value = {"ids": [], "documents": [], "metadatas": []}
        self.assertEqual(experiment.get_chunks_by_ocr_status(self.collection, "PAID"), [])

    # Purpose: Check invalid returned evidence.
    # Why: Detect a regression in ocr metadata filter experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_invalid_returned_evidence(self) -> None:
        for change in (
            {"documents": None}, {"metadatas": None}, {"documents": ["missing entries"]},
            {"ids": ["duplicate"] * 3}, {"documents": ["", "text", "text"]},
            {"metadatas": [None] * 3},
            {"metadatas": [{**self.metadata, "page": True}] * 3},
            {"metadatas": [{**self.metadata, "source": " "}] * 3},
        ):
            with self.subTest(change=change):
                self.collection.get.return_value = {**deepcopy(self.response), **change}
                with self.assertRaises(ValueError):
                    experiment.get_chunks_by_ocr_status(self.collection, "PAID")


class MetadataComparisonTests(unittest.TestCase):
    # Purpose: Prepare the test fixtures.
    # Why: Keep the tests independent and repeatable.
    # Input: Test instance or class from unittest.
    # Output: No return value; updates test resources.
    # Design: Run before the test scope.
    def setUp(self) -> None:
        self.collection = Mock()
        self.collection.name = "invoice_chunks_ocr_v1"
        self.collection.count.return_value = 12
        self.baseline = Mock()
        self.baseline.name = "invoice_chunks"
        self.client = Mock()
        self.client.get_collection.side_effect = [self.collection, self.baseline]

    # Purpose: Provide the run comparison helper for this test.
    # Why: Reuse the fixture or simulated operation.
    # Input: fingerprints (list[str] | None), empty (bool)
    # Output: Return str.
    # Design: Keep the helper local to the test scenario.
    def run_comparison(self, fingerprints: list[str] | None = None, empty: bool = False) -> str:
        # Purpose: Provide the exact matches helper for this test.
        # Why: Reuse the fixture or simulated operation.
        # Input: collection, status
        # Output: Return the computed result.
        # Design: Keep the helper local to the test scenario.
        def exact_matches(collection, status):
            if empty:
                return []
            return [
                {
                    "id": f"{status}-native", "text": "native invoice text", "source": "sample.pdf", "page": 0,
                    "metadata": {"ocr_status_terms": status, "ocr_raw_text": status},
                },
                {
                    "id": f"{status}-ocr", "text": status, "source": "sample.pdf", "page": 0,
                    "metadata": {"ocr_status_terms": status, "ocr_raw_text": status},
                },
            ]

        output = StringIO()
        with (
            patch.object(experiment, "verify_enriched_invoice_records"),
            patch.object(experiment.chromadb, "PersistentClient", return_value=self.client),
            patch.object(experiment, "collection_fingerprint", side_effect=fingerprints or ["baseline", "ocr", "baseline", "ocr"]),
            patch.object(experiment, "search_invoice_chunks", return_value=[]) as semantic,
            patch.object(experiment, "get_chunks_by_ocr_status", side_effect=exact_matches) as exact,
            redirect_stdout(output),
        ):
            experiment.main()
        for call, question in zip(semantic.call_args_list, experiment.STATUS_QUESTIONS.values(), strict=True):
            self.assertEqual(call.args, (question,))
            self.assertEqual(call.kwargs, {"limit": 3, "collection": self.collection})
        self.assertEqual(exact.call_count, 4)
        return output.getvalue()

    # Purpose: Check compares status text separately from inherited metadata.
    # Why: Detect a regression in ocr metadata filter experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_compares_status_text_separately_from_inherited_metadata(self) -> None:
        report = self.run_comparison()
        self.assertIn("PAID: semantic top-3 text matches=[]; exact metadata matches=2", report)
        self.assertIn("exact results containing status text=['PAID-ocr']", report)
        self.assertIn("without distances or relevance ranking", report)
        self.assertIn("Agent search_invoices still defaults to invoice_chunks", report)
        for collection in (self.collection, self.baseline):
            for operation in ("add", "upsert", "update", "modify", "delete"):
                getattr(collection, operation).assert_not_called()

    # Purpose: Check collection changes are reported.
    # Why: Detect a regression in ocr metadata filter experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_collection_changes_are_reported(self) -> None:
        with self.assertRaisesRegex(ValueError, "collection changed"):
            self.run_comparison(fingerprints=["baseline", "ocr", "changed baseline", "ocr"])

    # Purpose: Check empty results remain empty.
    # Why: Detect a regression in ocr metadata filter experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_empty_results_remain_empty(self) -> None:
        report = self.run_comparison(empty=True)
        self.assertEqual(report.count("No exact metadata matches."), 4)
        self.assertIn("exact metadata matches=0, PDF pages=[]", report)


if __name__ == "__main__":
    unittest.main()
