from copy import deepcopy
from hashlib import sha256
import json
import unittest
from unittest.mock import patch

from pydantic import ValidationError

from agent.invoice_agent import TOOLS
from ingestion.ocr_enrichment import OCR_HEADER
from retrieval.ocr_evidence_search import OcrStatusEvidence, SUPPORTED_STATUSES

from .ocr_status_search_tool import search_invoice_ocr_status


class OcrStatusToolTests(unittest.TestCase):
    # Purpose: Provide the evidence helper for this test.
    # Why: Reuse the fixture or simulated operation.
    # Input: status (str), page (int)
    # Output: Return OcrStatusEvidence.
    # Design: Keep the helper local to the test scenario.
    def evidence(self, status: str, page: int) -> OcrStatusEvidence:
        return {
            "id": f"sample-p{page}-c2",
            "text": (OCR_HEADER + status).strip(),
            "ocr_status": status,
            "source": "sample.pdf",
            "page": page,
            "metadata": {
                "source": "sample.pdf", "page": page, "start_index": 617,
                "document_sha256": sha256(b"sample PDF").hexdigest(),
                "ocr_image_sha256": sha256(f"image-{page}".encode()).hexdigest(),
                "ocr_engine": "RapidOCR", "ocr_image_index": 1,
                "ocr_enrichment_version": 1, "ocr_native_text_length": 615,
                "ocr_raw_text": status, "ocr_status_terms": status, "ocr_status_state": "detected",
            },
        }

    # Purpose: Check name and controlled input schema.
    # Why: Detect a regression in ocr status search tool.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_name_and_controlled_input_schema(self) -> None:
        self.assertEqual(search_invoice_ocr_status.name, "search_invoice_ocr_status")
        self.assertEqual(set(search_invoice_ocr_status.args), {"status"})
        self.assertEqual(search_invoice_ocr_status.args["status"]["type"], "string")
        self.assertEqual(search_invoice_ocr_status.args["status"]["enum"], list(SUPPORTED_STATUSES))
        self.assertIn("page", search_invoice_ocr_status.description.lower())

    # Purpose: Check direct invocation for all four statuses preserves evidence.
    # Why: Detect a regression in ocr status search tool.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_direct_invocation_for_all_four_statuses_preserves_evidence(self) -> None:
        for page, status in enumerate(SUPPORTED_STATUSES):
            with self.subTest(status=status):
                record = self.evidence(status, page)
                before = deepcopy(record)
                with patch("agent_tools.ocr_status_search_tool.search_ocr_status_evidence", return_value=[record]) as retrieve:
                    result = search_invoice_ocr_status.invoke({"status": status})
                retrieve.assert_called_once_with(status)
                self.assertIn(f"Source: {record['source']}\n", result)
                self.assertIn(f"Page: {page + 1}\n", result)
                self.assertIn(f"Page index: {page}\n", result)
                self.assertIn(f"Chunk ID: {record['id']}\n", result)
                self.assertIn(f"OCR-observed status: {status}\n", result)
                self.assertIn(f"Evidence:\n{record['text']}", result)
                provenance = json.loads(result.split("OCR provenance:\n", 1)[1].split("\n\nEvidence:", 1)[0])
                self.assertEqual(provenance, {
                    key: value for key, value in record["metadata"].items()
                    if key.startswith("ocr_") or key in ("document_sha256", "start_index")
                })
                self.assertEqual(record, before)
                self.assertNotIn("Distance:", result)
                self.assertIn("do not establish one invoice-wide payment state", result)

    # Purpose: Check multiple results keep their source pages and hashes.
    # Why: Detect a regression in ocr status search tool.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_multiple_results_keep_their_source_pages_and_hashes(self) -> None:
        records = [self.evidence("PAID", 0), self.evidence("PAID", 7)]
        records[1]["source"] = "another.pdf"
        records[1]["metadata"]["source"] = "another.pdf"
        records[1]["metadata"]["document_sha256"] = sha256(b"another PDF").hexdigest()
        with patch("agent_tools.ocr_status_search_tool.search_ocr_status_evidence", return_value=records) as retrieve:
            result = search_invoice_ocr_status.invoke({"status": "PAID"})
        retrieve.assert_called_once_with("PAID")
        self.assertIn("Result 1\nSource: sample.pdf\nPage: 1\n", result)
        self.assertIn("Result 2\nSource: another.pdf\nPage: 8\n", result)
        for record in records:
            self.assertIn(record["metadata"]["document_sha256"], result)
            self.assertIn(record["metadata"]["ocr_image_sha256"], result)

    # Purpose: Check invalid inputs fail before retrieval.
    # Why: Detect a regression in ocr status search tool.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_invalid_inputs_fail_before_retrieval(self) -> None:
        with patch("agent_tools.ocr_status_search_tool.search_ocr_status_evidence") as retrieve:
            for arguments in (
                {}, {"status": ""}, {"status": "paid"}, {"status": " PAID "},
                {"status": "PAID UNPAID"}, {"status": "APPROVED"},
                {"status": True}, {"status": None}, {"status": {"$ne": "PAID"}},
            ):
                with self.subTest(arguments=arguments):
                    with self.assertRaises(ValidationError):
                        search_invoice_ocr_status.invoke(arguments)
            retrieve.assert_not_called()

    # Purpose: Check absent evidence has a clear result.
    # Why: Detect a regression in ocr status search tool.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_absent_evidence_has_a_clear_result(self) -> None:
        with patch("agent_tools.ocr_status_search_tool.search_ocr_status_evidence", return_value=[]):
            result = search_invoice_ocr_status.invoke({"status": "PAID"})
        self.assertEqual(result, "No validated OCR evidence found for status PAID.")
        self.assertNotIn("Source:", result)

    # Purpose: Check retrieval failures are not reported as absent evidence.
    # Why: Detect a regression in ocr status search tool.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_retrieval_failures_are_not_reported_as_absent_evidence(self) -> None:
        for error in (ConnectionError("database unavailable"), ValueError("misaligned arrays")):
            with self.subTest(error=error):
                with patch("agent_tools.ocr_status_search_tool.search_ocr_status_evidence", side_effect=error):
                    with self.assertRaises(type(error)) as raised:
                        search_invoice_ocr_status.invoke({"status": "PAID"})
                self.assertIs(raised.exception, error)

    # Purpose: Check tool is registered with the existing agent.
    # Why: Detect a regression in ocr status search tool.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_tool_is_registered_with_the_existing_agent(self) -> None:
        self.assertIn(search_invoice_ocr_status.name, {tool.name for tool in TOOLS})
        self.assertIn("search_invoices", {tool.name for tool in TOOLS})


if __name__ == "__main__":
    unittest.main()
