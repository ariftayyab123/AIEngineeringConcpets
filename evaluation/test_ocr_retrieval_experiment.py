from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import Mock, patch

from . import ocr_retrieval_experiment as experiment


class OcrRetrievalExperimentTests(unittest.TestCase):
    # Purpose: Check queries only ocr collection and does not confuse paid with unpaid.
    # Why: Detect a regression in ocr retrieval experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_queries_only_ocr_collection_and_does_not_confuse_paid_with_unpaid(self) -> None:
        collection = Mock()
        collection.name = "invoice_chunks_ocr_v1"
        collection.count.return_value = 12
        baseline = Mock()
        baseline.name = "invoice_chunks"
        client = Mock()
        client.get_collection.side_effect = [collection, baseline]
        result = {
            "id": "sample-p1-c2", "text": "[OCR observation]\nUNPAID", "source": "sample.pdf",
            "page": 1, "distance": 0.25,
            "metadata": {"page": 1, "ocr_raw_text": "UNPAID", "ocr_engine": "RapidOCR"},
        }
        output = StringIO()
        with (
            patch.object(experiment, "verify_enriched_invoice_records") as verify,
            patch.object(experiment.chromadb, "PersistentClient", return_value=client),
            patch.object(experiment, "collection_fingerprint", return_value="unchanged"),
            patch.object(experiment, "search_invoice_chunks", return_value=[result]) as search,
            redirect_stdout(output),
        ):
            experiment.main()
        verify.assert_called_once_with()
        self.assertEqual(search.call_count, 4)
        for call, question in zip(search.call_args_list, experiment.STATUS_QUESTIONS.values(), strict=True):
            self.assertEqual(call.args, (question,))
            self.assertEqual(call.kwargs, {"limit": 3, "collection": collection})
        paid_section = output.getvalue().split("Requested status: UNPAID")[0]
        self.assertIn("Requested complete status word in text: False", paid_section)
        self.assertIn("PDF page: 2 | Page index: 1", output.getvalue())
        self.assertIn('"ocr_raw_text": "UNPAID"', output.getvalue())
        self.assertIn("Agent search_invoices still defaults to invoice_chunks", output.getvalue())

    # Purpose: Check empty retrieval does not invent evidence.
    # Why: Detect a regression in ocr retrieval experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_empty_retrieval_does_not_invent_evidence(self) -> None:
        collection = Mock()
        collection.name = "invoice_chunks_ocr_v1"
        baseline = Mock()
        baseline.name = "invoice_chunks"
        client = Mock()
        client.get_collection.side_effect = [collection, baseline]
        output = StringIO()
        with (
            patch.object(experiment, "verify_enriched_invoice_records"),
            patch.object(experiment.chromadb, "PersistentClient", return_value=client),
            patch.object(experiment, "collection_fingerprint", return_value="unchanged"),
            patch.object(experiment, "search_invoice_chunks", return_value=[]),
            redirect_stdout(output),
        ):
            experiment.main()
        self.assertEqual(output.getvalue().count("No evidence returned."), 4)


if __name__ == "__main__":
    unittest.main()
