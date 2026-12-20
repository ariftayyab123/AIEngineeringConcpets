"""Audit page-level invoice evidence extracted from a PDF."""

import argparse
import re
import sys
from pathlib import Path
from typing import TypedDict

from langchain_community.document_loaders import PyPDFLoader
from pypdf.errors import PdfReadError


DEFAULT_PDF = Path(__file__).resolve().parents[1] / "data" / "sample.pdf"
INVOICE_PATTERN = re.compile(r"\b13594027\b")
# Match the fixture's currency-before-amount format, allowing intervening whitespace.
CHARGE_PATTERN = re.compile(r"\bUSD\s+\$37\.50(?!\d|[.,]\d)", re.IGNORECASE)
STATUS_PATTERN = re.compile(r"\b(?:PAID|UNPAID|REFUNDED|CANCELLED)\b", re.IGNORECASE)


class PageAudit(TypedDict):
    """Page-level text findings.

    status_evidence_missing means no recognized status term was found in extracted
    page text. The PDF can still contain visual status evidence. A detected term
    alone does not establish the invoice's payment status.
    """

    page: int
    text_length: int
    invoice_number_found: bool
    amount_found: bool
    detected_statuses: list[str]
    status_evidence_missing: bool


# The extracted native text may contain status words, but PAID is also part of
# UNPAID. Whole-word matching avoids that substring error. The returned list
# records recognized text observations; even a recognized term does not
# establish an invoice-wide business status.
def detect_status_terms(text: str) -> list[str]:
    """Return unique complete payment-status words in uppercase, sorted by name."""
    return sorted({match.upper() for match in STATUS_PATTERN.findall(text)})


# Inspect each page independently and record native text length, invoice
# identity, charge and detected status words. These checks compare against the
# known sample fixture. Missing OCR words are an extraction-quality signal, and
# a completely empty extraction is an error.
def audit_pdf(pdf_path: Path) -> list[PageAudit]:
    """Inspect extracted invoice fields on each PDF page."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"No PDF file found at '{pdf_path}'.")
    if not pdf_path.is_file():
        raise ValueError(f"PDF path must point to a regular file: '{pdf_path}'.")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file: '{pdf_path}'.")

    pages = PyPDFLoader(file_path=str(pdf_path), mode="page").load()
    if not pages:
        raise ValueError("PDF extraction returned no pages.")
    records: list[PageAudit] = []
    for page in pages:
        text = page.page_content
        page_index = page.metadata.get("page")
        if type(page_index) is not int or page_index < 0:
            raise ValueError("Extracted page is missing a valid zero-based page index.")
        statuses = detect_status_terms(text)
        records.append({
            "page": page_index,
            "text_length": len(text),
            "invoice_number_found": bool(INVOICE_PATTERN.search(text)),
            "amount_found": bool(CHARGE_PATTERN.search(text)),
            "detected_statuses": statuses,
            "status_evidence_missing": not statuses,
        })
    return records


# Purpose: Audit the PDF extraction.
# Why: Allow the extraction audit workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output and an integer exit code.
# Design: Use the module workflow and report its result.
def main() -> int:
    parser = argparse.ArgumentParser(description="Audit extracted invoice fields and payment-status terms.")
    parser.add_argument("pdf_path", nargs="?", type=Path, default=DEFAULT_PDF)
    pdf_path = parser.parse_args().pdf_path

    try:
        records = audit_pdf(pdf_path)
    except (OSError, ValueError, PdfReadError) as error:
        print(f"Error: Could not read PDF '{pdf_path}': {error}", file=sys.stderr)
        return 1

    print("PDF Extraction Audit")
    print(f"Total pages: {len(records)}")
    for record in records:
        statuses = record["detected_statuses"]
        print(f"\nPage: {record['page'] + 1}")
        print(f"Extracted text length: {record['text_length']}")
        print(f"Invoice number 13594027 found: {record['invoice_number_found']}")
        print(f"Charge USD $37.50 found: {record['amount_found']}")
        print(f"Detected payment-status terms: {', '.join(statuses) or 'NONE'}")
        print(f"Important status evidence missing: {record['status_evidence_missing']}")
        if record["status_evidence_missing"]:
            print("Warning: Extracted text contains no recognized payment-status terms.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
