import unittest

from langchain_core.messages import AIMessage, ToolMessage

from ingestion.ocr_enrichment import OCR_HEADER

from .agent_tool_evaluators import evaluate_agent_tool_case
from .test_cases import AGENT_TOOL_CASES


class AgentToolEvaluatorTests(unittest.TestCase):
    # Purpose: Provide the history helper for this test.
    # Why: Reuse the fixture or simulated operation.
    # Input: No explicit arguments.
    # Output: Return the computed result.
    # Design: Keep the helper local to the test scenario.
    def history(self):
        return [
            AIMessage(content="", tool_calls=[{
                "name": "search_invoice_ocr_status", "args": {"status": "PAID"}, "id": "call-paid",
            }]),
            ToolMessage(
                content="Result 1\nSource: sample.pdf\nPage: 1\n\nEvidence:\n" + OCR_HEADER.strip() + "\nPAID",
                tool_call_id="call-paid",
            ),
            AIMessage(content="Page 1 is marked PAID (sample.pdf, page 1)."),
        ]

    # Purpose: Check valid ocr trace answer and citation.
    # Why: Detect a regression in agent tool evaluators.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_valid_ocr_trace_answer_and_citation(self) -> None:
        checks = evaluate_agent_tool_case(self.history(), AGENT_TOOL_CASES[0])
        self.assertTrue(all(check["passed"] for check in checks.values()), checks)

    # Purpose: Check qwen page first citation.
    # Why: Detect a regression in agent tool evaluators.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_qwen_page_first_citation(self) -> None:
        for answer, expected in (
            ("Page 1 of sample.pdf is marked PAID.", True),
            ("Page 1 of the document sample.pdf is marked PAID.", True),
            ("Page 1 of the document `sample.pdf` is marked PAID.", True),
            ("Page 2 of sample.pdf is marked PAID.", False),
            ("Page 1 of other.pdf is marked PAID.", False),
            ("Page 1 of other-sample.pdf is marked PAID.", False),
        ):
            with self.subTest(answer=answer):
                messages = self.history()
                messages[-1] = AIMessage(content=answer)
                checks = evaluate_agent_tool_case(messages, AGENT_TOOL_CASES[0])
                self.assertEqual(checks["citation"]["passed"], expected, checks)

    # Purpose: Check status argument call id and tool success are required.
    # Why: Detect a regression in agent tool evaluators.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_status_argument_call_id_and_tool_success_are_required(self) -> None:
        for case in ("wrong status", "query argument", "wrong ID", "tool error", "out of order", "UNPAID evidence"):
            with self.subTest(case=case):
                messages = self.history()
                if case == "wrong status":
                    messages[0].tool_calls[0]["args"] = {"status": "UNPAID"}
                elif case == "query argument":
                    messages[0].tool_calls[0]["args"] = {"query": "PAID"}
                elif case == "wrong ID":
                    messages[1].tool_call_id = "another-call"
                elif case == "tool error":
                    messages[1].status = "error"
                elif case == "out of order":
                    messages[0], messages[1] = messages[1], messages[0]
                else:
                    messages[1].content = messages[1].content.replace("\nPAID", "\nUNPAID")
                checks = evaluate_agent_tool_case(messages, AGENT_TOOL_CASES[0])
                self.assertFalse(checks["trace"]["passed"], checks)
                self.assertFalse(checks["citation"]["passed"], checks)

    # Purpose: Check answer and citation fail independently of successful tool trace.
    # Why: Detect a regression in agent tool evaluators.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_answer_and_citation_fail_independently_of_successful_tool_trace(self) -> None:
        for answer in (
            "Page 2 is marked PAID (sample.pdf, page 2).",
            "Page 1 is marked UNPAID (sample.pdf, page 1).",
            "Page 1 is marked PAID.",
            "Page 1 is marked PAID (other.pdf, page 1).",
            "",
        ):
            with self.subTest(answer=answer):
                messages = self.history()
                messages[-1] = AIMessage(content=answer)
                checks = evaluate_agent_tool_case(messages, AGENT_TOOL_CASES[0])
                self.assertTrue(checks["trace"]["passed"])
                self.assertFalse(all(check["passed"] for check in checks.values()), checks)
        messages = self.history()[:-1]
        checks = evaluate_agent_tool_case(messages, AGENT_TOOL_CASES[0])
        self.assertFalse(checks["answer"]["passed"])
        self.assertFalse(checks["citation"]["passed"])

    # Purpose: Check captured membership answer without citation fails.
    # Why: Detect a regression in agent tool evaluators.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_captured_membership_answer_without_citation_fails(self) -> None:
        messages = [
            AIMessage(content="", tool_calls=[{
                "name": "search_invoices", "args": {"query": "monthly membership charge"}, "id": "membership-call",
            }]),
            ToolMessage(
                content="Result 1\nSource: sample.pdf\nPage: 2\n\nEvidence:\nPremium Membership - Monthly\nUSD $37.50",
                tool_call_id="membership-call",
            ),
            AIMessage(content=(
                'The monthly membership charge is **USD $37.50**. This is for a "Premium Membership - Monthly" '
                "billed to John Smith on 06/23/2018."
            )),
        ]
        checks = evaluate_agent_tool_case(messages, AGENT_TOOL_CASES[2])
        self.assertTrue(checks["trace"]["passed"])
        self.assertTrue(checks["answer"]["passed"])
        self.assertFalse(checks["citation"]["passed"])

    # Purpose: Check two supported conflicting stamps are sufficient.
    # Why: Detect a regression in agent tool evaluators.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_two_supported_conflicting_stamps_are_sufficient(self) -> None:
        messages = [
            AIMessage(content="", tool_calls=[{"name": "search_invoices", "args": {"query": "invoice 13594027"}, "id": "identity"}]),
            ToolMessage(content="Invoice #13594027", tool_call_id="identity"),
        ]
        for status, page in (("PAID", 1), ("UNPAID", 2)):
            messages.extend([
                AIMessage(content="", tool_calls=[{"name": "search_invoice_ocr_status", "args": {"status": status}, "id": status}]),
                ToolMessage(content=f"Result 1\nSource: sample.pdf\nPage: {page}\n\nEvidence:\n{OCR_HEADER.strip()}\n{status}", tool_call_id=status),
            ])
        answer = (
            "Based on the available evidence, I cannot confirm whether invoice 13594027 was paid. "
            "The document contains conflicting page-level status stamps:\n"
            "A PAID stamp is observed on page 1 of sample.pdf.\n"
            "An UNPAID stamp is observed on page 2 of sample.pdf.\n"
            "These differing stamps do not establish one authoritative invoice-wide payment state."
        )
        messages.append(AIMessage(content=answer))
        checks = evaluate_agent_tool_case(messages, AGENT_TOOL_CASES[3])
        self.assertTrue(all(check["passed"] for check in checks.values()), checks)
        messages[-1] = AIMessage(content=answer + " But the invoice was paid.")
        self.assertFalse(evaluate_agent_tool_case(messages, AGENT_TOOL_CASES[3])["payment_abstention"]["passed"])
        single_observation = messages[:4] + [AIMessage(content=answer)]
        self.assertFalse(all(check["passed"] for check in evaluate_agent_tool_case(single_observation, AGENT_TOOL_CASES[3]).values()))


if __name__ == "__main__":
    unittest.main()
