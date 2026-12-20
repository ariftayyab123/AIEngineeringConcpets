import unittest

from langchain_core.messages import AIMessage, ToolMessage

from .evaluators import evaluate_citation, extract_source_page_references


class CitationParserTests(unittest.TestCase):
    # Purpose: Check lists and ranges are parsed without expanding ranges.
    # Why: Detect a regression in citation parser.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_lists_and_ranges_are_parsed_without_expanding_ranges(self) -> None:
        for answer, expected in (
            ("[sample.pdf, page 1]", [(1, 1)]),
            ("Pages 1, 2, and 3 of sample.pdf", [(1, 1), (2, 2), (3, 3)]),
            ("sample.pdf, pages 1-3 and 5", [(1, 3), (5, 5)]),
            ("pages 1–999999999 of the document `sample.pdf`", [(1, 999999999)]),
        ):
            with self.subTest(answer=answer):
                self.assertEqual(extract_source_page_references(answer, "sample.pdf"), expected)

    # Purpose: Check missing ambiguous and invalid references.
    # Why: Detect a regression in citation parser.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_missing_ambiguous_and_invalid_references(self) -> None:
        for answer in (
            "sample.pdf. Pages reviewed: 1, 2, and 3.",
            "Page 1 of other-sample.pdf", "sample.pdf, page 1.5",
            "sample.pdf, pages 0, 1", "sample.pdf, pages 3-1",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(extract_source_page_references(answer, "sample.pdf"), [])


class CitationContractTests(unittest.TestCase):
    # Purpose: Provide the check citation helper for this test.
    # Why: Reuse the fixture or simulated operation.
    # Input: answer (str), evidence_page (int)
    # Output: Return dict.
    # Design: Keep the helper local to the test scenario.
    def check_citation(self, answer: str, evidence_page: int = 1) -> dict:
        messages = [
            AIMessage(content="", tool_calls=[{
                "name": "search_invoices", "args": {"query": "membership charge"}, "id": "citation-call",
            }]),
            ToolMessage(
                content=f"Result 1\nSource: sample.pdf\nPage: {evidence_page}\n\nEvidence:\nPremium Membership - Monthly\nUSD $37.50",
                tool_call_id="citation-call",
            ),
            AIMessage(content=answer),
        ]
        return evaluate_citation(messages, "search_invoices", "sample.pdf", "USD $37.50", "Premium Membership - Monthly")

    # Purpose: Check singular source page formats.
    # Why: Detect a regression in citation parser.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_singular_source_page_formats(self) -> None:
        for answer in (
            "The charge is USD $37.50 (sample.pdf, page 1).",
            "The charge is USD $37.50 [sample.pdf, page 1].",
            "Page 1 of sample.pdf supports the charge.",
            "Page 1 of the document `sample.pdf` supports the charge.",
        ):
            with self.subTest(answer=answer):
                self.assertTrue(self.check_citation(answer)["passed"])

    # Purpose: Check source bound plural lists support each explicit page.
    # Why: Detect a regression in citation parser.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_source_bound_plural_lists_support_each_explicit_page(self) -> None:
        for answer in (
            "The charge is supported by sample.pdf, pages 1, 2, and 3.",
            "The charge is supported by pages 1, 2, and 3 of sample.pdf.",
            "The charge is supported by pages 1, 2 and 3 of the document `sample.pdf`.",
            "The charge is supported by [sample.pdf, pages 1 and 3].",
        ):
            with self.subTest(answer=answer):
                self.assertTrue(self.check_citation(answer, evidence_page=3)["passed"])

    # Purpose: Check source bound ranges support an interior page.
    # Why: Detect a regression in citation parser.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_source_bound_ranges_support_an_interior_page(self) -> None:
        for answer in (
            "The charge is supported by (sample.pdf, pages 1-3).",
            "The charge is supported by pages 1–3 of sample.pdf.",
        ):
            with self.subTest(answer=answer):
                self.assertTrue(self.check_citation(answer, evidence_page=2)["passed"])

    # Purpose: Check no identifiable or supported source page is rejected.
    # Why: Detect a regression in citation parser.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_no_identifiable_or_supported_source_page_is_rejected(self) -> None:
        for answer in (
            "The charge is USD $37.50.",
            "The charge is in sample.pdf.",
            "The charge is on pages 1, 2, and 3.",
            "The charge is in sample.pdf. Retrieved pages include 1, 2, and 3.",
            "Pages 1, 2, and 3 of other.pdf support the charge. Also see sample.pdf.",
            "Pages 1, 2, and 3 of other-sample.pdf support the charge.",
            "The charge is supported by (sample.pdf, pages 2, 3).",
            "The charge is supported by (sample.pdf, pages 0).",
            "The charge is supported by (sample.pdf, pages 3-1).",
            "The charge is supported by (sample.pdf, page 1.5).",
        ):
            with self.subTest(answer=answer):
                self.assertFalse(self.check_citation(answer, evidence_page=1)["passed"])


if __name__ == "__main__":
    unittest.main()
