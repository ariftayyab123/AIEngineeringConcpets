from copy import deepcopy
from hashlib import sha256
import unittest
from unittest.mock import patch

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from evaluation.agent_tool_evaluators import evaluate_agent_tool_case
from evaluation.test_cases import AGENT_TOOL_CASES
from ingestion.ocr_enrichment import OCR_HEADER

from .invoice_agent import TOOLS, build_invoice_agent


class ToolCallingTestModel(FakeMessagesListChatModel):
    # Purpose: Provide the bind tools helper for this test.
    # Why: Reuse the fixture or simulated operation.
    # Input: tools, **kwargs
    # Output: Return the computed result.
    # Design: Keep the helper local to the test scenario.
    def bind_tools(self, tools, **kwargs):
        return self


class InvoiceAgentTests(unittest.TestCase):
    # Purpose: Check both tools share one model initialization.
    # Why: Detect a regression in invoice agent.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_both_tools_share_one_model_initialization(self) -> None:
        model = ToolCallingTestModel(responses=[AIMessage(content="test")])
        with patch("agent.invoice_agent.initialize_model", return_value=model) as initialize:
            with patch("agent.invoice_agent.create_agent") as create:
                build_invoice_agent()
        initialize.assert_called_once_with()
        self.assertIs(create.call_args.kwargs["model"], model)
        self.assertEqual([tool.name for tool in TOOLS], ["search_invoices", "search_invoice_ocr_status"])

    # Purpose: Check runtime executes tools and preserves matching call ids.
    # Why: Detect a regression in invoice agent.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_runtime_executes_tools_and_preserves_matching_call_ids(self) -> None:
        semantic_chunk = {
            "id": "sample-p0-c0", "source": "sample.pdf", "page": 0, "distance": 0.2,
            "text": "Invoice #13594027\nPremium Membership - Monthly\nUSD $37.50",
        }
        observations = {
            status: {
                "id": f"sample-p{page}-c2", "text": (OCR_HEADER + status).strip(),
                "source": "sample.pdf", "page": page, "ocr_status": status,
                "metadata": {
                    "ocr_raw_text": status, "ocr_engine": "RapidOCR",
                    "document_sha256": sha256(b"sample PDF").hexdigest(),
                    "ocr_image_sha256": sha256(f"image-{page}".encode()).hexdigest(),
                },
            }
            for page, status in enumerate(("PAID", "UNPAID", "REFUNDED", "CANCELLED"))
        }
        for case in AGENT_TOOL_CASES:
            with self.subTest(case=case["id"]):
                calls = []
                if case["category"] == "ocr_status":
                    calls = [{"name": "search_invoice_ocr_status", "args": {"status": case["status"]}, "id": "ocr-call"}]
                    answer = f"Page {case['page']} is marked {case['status']} (sample.pdf, page {case['page']})."
                elif case["category"] == "membership":
                    calls = [{"name": "search_invoices", "args": {"query": case["question"]}, "id": "invoice-call"}]
                    answer = "The monthly membership charge is USD $37.50 (sample.pdf, page 1). A charge does not confirm payment."
                elif case["category"] == "payment_conflict":
                    calls = [{"name": "search_invoices", "args": {"query": "invoice 13594027"}, "id": "invoice-call"}]
                    calls.extend({"name": "search_invoice_ocr_status", "args": {"status": status}, "id": f"ocr-{status}"} for status in observations)
                    answer = "I cannot confirm whether invoice 13594027 was paid because the pages have conflicting stamps.\n"
                    answer += "\n".join(f"Page {page + 1} is marked {status} (sample.pdf, page {page + 1})." for page, status in enumerate(observations))
                else:
                    answer = "The invoice documents do not contain weather information."
                responses = ([AIMessage(content="", tool_calls=calls)] if calls else []) + [AIMessage(content=answer)]
                model = ToolCallingTestModel(responses=responses)
                with (
                    patch("agent.invoice_agent.initialize_model", return_value=model),
                    patch("agent_tools.invoice_search_tool.search_invoice_chunks", return_value=[semantic_chunk]),
                    patch("agent_tools.ocr_status_search_tool.search_ocr_status_evidence", side_effect=lambda status: [deepcopy(observations[status])]),
                ):
                    result = build_invoice_agent().invoke({"messages": [HumanMessage(content=case["question"])]})
                checks = evaluate_agent_tool_case(result["messages"], case)
                self.assertTrue(all(check["passed"] for check in checks.values()), checks)
                tool_results = [message for message in result["messages"] if isinstance(message, ToolMessage)]
                self.assertEqual({message.tool_call_id for message in tool_results}, {call["id"] for call in calls})
                self.assertTrue(all(message.status == "success" for message in tool_results))


if __name__ == "__main__":
    unittest.main()
