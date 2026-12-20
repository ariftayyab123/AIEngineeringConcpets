from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from .extraction_audit import audit_pdf, detect_status_terms


class StatusTermTests(unittest.TestCase):
    # Purpose: Check complete status words.
    # Why: Detect a regression in extraction audit.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_complete_status_words(self) -> None:
        for case_id, text, expected in (
            ("S01", "PAID", ["PAID"]),
            ("S02", "UNPAID", ["UNPAID"]),
            ("S03", "REFUNDED", ["REFUNDED"]),
            ("S04", "CANCELLED", ["CANCELLED"]),
            ("S05", "PREPAID", []),
            ("S06", "No payment status", []),
            ("S07", "paid", ["PAID"]),
            ("empty", "", []),
            ("duplicates", "paid PAID", ["PAID"]),
            ("multiple", "UNPAID; refunded, CANCELLED.", ["CANCELLED", "REFUNDED", "UNPAID"]),
        ):
            with self.subTest(case=case_id):
                self.assertEqual(detect_status_terms(text), expected)


class AuditPdfTests(unittest.TestCase):
    # Purpose: Check no extracted pages.
    # Why: Detect a regression in extraction audit.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_no_extracted_pages(self) -> None:
        with TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "empty.pdf"
            pdf_path.touch()
            with patch("ingestion.extraction_audit.PyPDFLoader") as loader:
                loader.return_value.load.return_value = []
                with self.assertRaisesRegex(ValueError, "extraction returned no pages"):
                    audit_pdf(pdf_path)

    # Purpose: Check charge format.
    # Why: Detect a regression in extraction audit.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_charge_format(self) -> None:
        cases = [
            ("USD $37.50", True),
            ("USD\n$37.50", True),
            ("$37.50 USD", False),
            ("USD$37.50", False),
            ("USD $37.500", False),
            ("USD $37.50,1", False),
        ]
        with TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "charges.pdf"
            pdf_path.touch()
            with patch("ingestion.extraction_audit.PyPDFLoader") as loader:
                loader.return_value.load.return_value = [
                    Document(page_content=text, metadata={"page": index})
                    for index, (text, _) in enumerate(cases)
                ]
                records = audit_pdf(pdf_path)
        for (text, expected), record in zip(cases, records, strict=True):
            with self.subTest(text=text):
                self.assertEqual(record["amount_found"], expected)

    # Purpose: Check page records.
    # Why: Detect a regression in extraction audit.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_page_records(self) -> None:
        text = "Invoice #13594027 USD\n$37.50 UNPAID"
        pages = [
            Document(page_content=text, metadata={"page": 0}),
            Document(page_content="", metadata={"page": 1}),
        ]
        with TemporaryDirectory() as directory:
            pdf_path = Path(directory) / "sample.PDF"
            pdf_path.touch()
            with patch("ingestion.extraction_audit.PyPDFLoader") as loader:
                loader.return_value.load.return_value = pages
                records = audit_pdf(pdf_path)
                loader.assert_called_once_with(file_path=str(pdf_path), mode="page")
        self.assertEqual(records, [
            {
                "page": 0, "text_length": len(text), "invoice_number_found": True,
                "amount_found": True, "detected_statuses": ["UNPAID"],
                "status_evidence_missing": False,
            },
            {
                "page": 1, "text_length": 0, "invoice_number_found": False,
                "amount_found": False, "detected_statuses": [],
                "status_evidence_missing": True,
            },
        ])

    # Purpose: Check invalid paths.
    # Why: Detect a regression in extraction audit.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_invalid_paths(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("ingestion.extraction_audit.PyPDFLoader") as loader:
                with self.assertRaises(FileNotFoundError):
                    audit_pdf(root / "missing.pdf")
                with self.assertRaises(ValueError):
                    audit_pdf(root)
                other = root / "sample.txt"
                other.touch()
                with self.assertRaises(ValueError):
                    audit_pdf(other)
                loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
