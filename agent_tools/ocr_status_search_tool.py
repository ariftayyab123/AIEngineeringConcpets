"""Expose validated OCR evidence as a directly testable LangChain tool."""

import json
from typing import Literal

from langchain.tools import tool

from retrieval.ocr_evidence_search import SUPPORTED_STATUSES, search_ocr_status_evidence


# Purpose: Retrieve and format OCR stamp evidence.
# Why: Give the agent source pages and observed status words.
# Input: status (Literal['PAID', 'UNPAID', 'REFUNDED', 'CANCELLED'])
# Output: Formatted evidence text.
# Design: Use controlled uppercase status terms and one-based pages.
@tool
def search_invoice_ocr_status(status: Literal["PAID", "UNPAID", "REFUNDED", "CANCELLED"]) -> str:
    """Return validated OCR status-stamp evidence with source pages and provenance.

    Use a controlled uppercase status: PAID, UNPAID, REFUNDED or CANCELLED.
    Page stamps do not establish a single invoice-wide payment state.
    """
    records = search_ocr_status_evidence(status)
    if not records:
        return f"No validated OCR evidence found for status {status}."

    results: list[str] = []
    for number, record in enumerate(records, start=1):
        provenance = {
            key: value for key, value in record["metadata"].items()
            if key.startswith("ocr_") or key in ("document_sha256", "start_index")
        }
        results.append(
            f"Result {number}\n"
            f"Source: {record['source']}\n"
            f"Page: {record['page'] + 1}\n"
            f"Page index: {record['page']}\n"
            f"Chunk ID: {record['id']}\n"
            f"OCR-observed status: {record['ocr_status']}\n"
            f"OCR provenance:\n{json.dumps(provenance, indent=2, ensure_ascii=False, sort_keys=True)}\n\n"
            f"Evidence:\n{record['text']}"
        )
    return "\n\n".join(results) + (
        "\n\nThese are page-level OCR observations. Differing page stamps do not "
        "establish one invoice-wide payment state."
    )


# Purpose: Run the OCR status tool example.
# Why: Allow the ocr status search tool workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output.
# Design: Use the module workflow and report its result.
def main() -> None:
    print(f"Tool: {search_invoice_ocr_status.name}")
    print(f"Input schema: {json.dumps(search_invoice_ocr_status.args, sort_keys=True)}")
    for status in SUPPORTED_STATUSES:
        print(f"\nRequested status: {status}")
        print(search_invoice_ocr_status.invoke({"status": status}))


if __name__ == "__main__":
    main()
