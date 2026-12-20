import unittest

from .invoice_table_extraction import extract_line_items, structured_money_lines


class InvoiceTableExtractionTests(unittest.TestCase):
    # Purpose: Check labels quantity unit price and total independently.
    # Why: Detect a regression in invoice table extraction.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_labels_quantity_unit_price_and_total_independently(self):
        text = "ENG-PE-  Structural engineer  110.0  Hour  $295.00  $32,450.00"
        item, = extract_line_items(text)
        self.assertEqual(item["quantity"], "110.0")
        self.assertEqual(item["rate"], "295.00")
        self.assertEqual(item["total"], "32450.00")
        self.assertTrue(item["arithmetic_matches"])
        self.assertIn("line total USD: 32450.00", structured_money_lines(text)[0])

    # Purpose: Check preserves printed total when arithmetic differs.
    # Why: Detect a regression in invoice table extraction.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_preserves_printed_total_when_arithmetic_differs(self):
        row, = extract_line_items("SKU-001  Service  2  Hour  $10.00  $19.00")
        self.assertEqual(row["total"], "19.00")
        self.assertFalse(row["arithmetic_matches"])

    # Purpose: Check preserves summary and date rows.
    # Why: Detect a regression in invoice table extraction.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_preserves_summary_and_date_rows(self):
        text = "Payment Due Date August 1, 2026\nSales Tax  $0.00"
        self.assertEqual(extract_line_items(text), [])
        self.assertEqual(structured_money_lines(text), text.splitlines())
