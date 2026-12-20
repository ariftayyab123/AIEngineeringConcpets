import unittest

from .commercial_invoice_fields import format_invoice_evidence


class CommercialInvoiceProvenanceTests(unittest.TestCase):
    # Purpose: Check heading only page is not citable and each row has source.
    # Why: Detect a regression in commercial invoice provenance.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_heading_only_page_is_not_citable_and_each_row_has_source(self):
        for invoice, heading_page in (("INV-2026-8853", 14), ("INV-2026-8854", 15)):
            with self.subTest(invoice=invoice):
                source = "invoice.pdf"
                result = {
                    "documents": ["Invoice heading", "Payment Due Date October 14, 2026\nSKU-1  Service  2  Hour  $10.00  $20.00"],
                    "metadatas": [{"invoice_id": invoice, "source": source, "page": page}
                                  for page in (heading_page, heading_page + 1)],
                }
                evidence = format_invoice_evidence(invoice, result, structured=True)
                self.assertNotIn(f"page {heading_page}\n", evidence)
                self.assertNotIn(f"page {heading_page} |", evidence)
                self.assertIn(f"Payment Due Date October 14, 2026 | Source: {source}, page {heading_page + 1}", evidence)
                self.assertIn(f"line total USD: 20.00 | Source: {source}, page {heading_page + 1}", evidence)

    # Purpose: Check wrong invoice remains rejected even if heading only.
    # Why: Detect a regression in commercial invoice provenance.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_wrong_invoice_remains_rejected_even_if_heading_only(self):
        with self.assertRaisesRegex(ValueError, "Wrong invoice"):
            format_invoice_evidence("expected", {"documents": ["heading"], "metadatas": [
                {"invoice_id": "other", "source": "invoice.pdf", "page": 1},
            ]}, structured=True)
