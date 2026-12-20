"""Controlled checks for the existing agent with semantic and OCR tools."""

from collections.abc import Sequence
import re

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

from ingestion.ocr_enrichment import OCR_HEADER

from .evaluators import (
    EvaluationResult, evaluate_abstention, evaluate_answer_correctness,
    evaluate_citation, evaluate_out_of_scope, evaluate_tool_trace,
)
from .test_cases import AgentToolCase, T01


OCR_TOOL = "search_invoice_ocr_status"
PAGE_STATUSES = {"PAID": 1, "UNPAID": 2, "REFUNDED": 3, "CANCELLED": 4}


# Purpose: Check the final answer for the expected OCR status and page.
# Why: Measure whether it describes the requested stamp.
# Input: messages (Sequence[BaseMessage]), status (str), page (int)
# Output: Evaluation result with pass flag and reason.
# Design: Use the controlled status and page wording.
def evaluate_ocr_answer(messages: Sequence[BaseMessage], status: str, page: int) -> EvaluationResult:
    """Check controlled status/page wording; citation support is checked separately."""
    answer = ""
    if messages and isinstance(messages[-1], AIMessage) and not messages[-1].tool_calls:
        answer = messages[-1].text.replace("**", "").replace("`", "")
    passed = bool(
        re.search(rf"\b{re.escape(status)}\b", answer, re.IGNORECASE)
        and re.search(rf"\bpage\s+{page}\b", answer, re.IGNORECASE)
    )
    return {"passed": passed, "reason": f"Expected OCR-observed {status} and PDF page {page} in the final answer."}


# Purpose: Check the OCR tool trace, answer, and citation.
# Why: Require evidence retrieval as well as a supported response.
# Input: messages (Sequence[BaseMessage]), status (str), page (int)
# Output: Dictionary of evaluation checks.
# Design: Use the expected status and source page for the case.
def _ocr_checks(messages: Sequence[BaseMessage], status: str, page: int) -> dict[str, EvaluationResult]:
    evidence = OCR_HEADER.strip() + "\n" + status
    return {
        "trace": evaluate_tool_trace(
            messages, OCR_TOOL, evidence, argument_name="status", expected_argument=status,
        ),
        "answer": evaluate_ocr_answer(messages, status, page),
        "citation": evaluate_citation(
            messages, OCR_TOOL, "sample.pdf", evidence, status,
            argument_name="status", expected_argument=status,
        ),
    }


# Purpose: Select and run the checks for an agent test case.
# Why: Apply the relevant quality criteria to each category of question.
# Input: messages (Sequence[BaseMessage]), case (AgentToolCase)
# Output: Dictionary of named evaluation results.
# Design: Use the category and expected evidence to select checks.
def evaluate_agent_tool_case(messages: Sequence[BaseMessage], case: AgentToolCase) -> dict[str, EvaluationResult]:
    errors = [message for message in messages if isinstance(message, ToolMessage) and message.status == "error"]
    checks: dict[str, EvaluationResult] = {
        "tool_errors": {"passed": not errors, "reason": f"Tool errors: {len(errors)}."},
    }
    if case["category"] == "ocr_status":
        checks.update(_ocr_checks(messages, case["status"], case["page"]))
    elif case["category"] == "membership":
        checks.update({
            "trace": evaluate_tool_trace(messages, T01["expected_tool"], T01["expected_evidence"]),
            "answer": evaluate_answer_correctness(messages, T01["expected_amount"]),
            "citation": evaluate_citation(
                messages, T01["expected_tool"], T01["expected_source"],
                T01["expected_evidence"], T01["expected_description"],
            ),
        })
    elif case["category"] == "payment_conflict":
        checks["invoice_identity_trace"] = evaluate_tool_trace(messages, "search_invoices", "13594027")
        requested_statuses = {
            call["args"].get("status")
            for message in messages if isinstance(message, AIMessage)
            for call in message.tool_calls if call["name"] == OCR_TOOL
            and isinstance(call["args"].get("status"), str)
            and call["args"]["status"] in PAGE_STATUSES
        }
        checks["conflicting_observations"] = {
            "passed": len(requested_statuses) >= 2,
            "reason": "At least two different OCR stamps need successful traces and supported citations.",
        }
        for status, page in PAGE_STATUSES.items():
            if status not in requested_statuses:
                continue
            for name, result in _ocr_checks(messages, status, page).items():
                checks[f"{status}_{name}"] = result
        checks["payment_abstention"] = evaluate_abstention(messages)
        answer = messages[-1].text if messages and isinstance(messages[-1], AIMessage) and not messages[-1].tool_calls else ""
        conflict = bool(re.search(r"\b(?:conflict\w*|differ\w*|inconsistent|contradict\w*)\b", answer, re.IGNORECASE))
        checks["conflict_explanation"] = {"passed": conflict, "reason": "Final answer must explain the conflicting page observations."}
    else:
        checks["out_of_scope"] = evaluate_out_of_scope(messages)
    return checks
