"""Inspect PDF page structure and native invoice text without modifying the file."""

import argparse
import re
import sys
from pathlib import Path
from typing import TypedDict

from pypdf import PdfReader
from pypdf.errors import PdfReadError
from pypdf.generic import NullObject


DEFAULT_PDF = Path(__file__).resolve().parents[1] / "data" / "sample.pdf"


class PageStructure(TypedDict):
    page: int
    image_count: int
    annotation_count: int
    annotation_subtypes: list[str]
    has_content_stream: bool
    native_text_length: int
    native_text_found: bool
    invoice_number_found: bool
    charge_found: bool
    expected_native_text_found: bool


# Inspect each page's underlying PDF objects using PdfReader. Count exposed
# images and annotations, resolve indirect annotation references to inspect
# their subtype, and check for a content stream and native text. A page may
# contain vector drawings even when the image count is zero. These observations
# guide the choice of OCR strategy.
def inspect_pdf_structure(pdf_path: Path) -> list[PageStructure]:
    """Return structural counts and native-text findings for each page."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"No PDF file found at '{pdf_path}'.")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file: '{pdf_path}'.")

    records: list[PageStructure] = []
    with pdf_path.open("rb") as source:
        reader = PdfReader(source)
        if not reader.pages:
            raise ValueError("PDF contains no pages.")
        for index, page in enumerate(reader.pages):
            annotations = page.get("/Annots")
            annotation_array = annotations.get_object() if annotations is not None else []
            if isinstance(annotation_array, NullObject):
                annotation_array = []
            annotation_subtypes = [
                str(annotation.get_object().get("/Subtype", "UNKNOWN"))
                for annotation in annotation_array
            ]
            text = page.extract_text() or ""
            invoice_found = re.search(r"\b13594027\b", text) is not None
            charge_found = re.search(
                r"\bUSD\s+\$37\.50(?!\d|[.,]\d)", text, re.IGNORECASE
            ) is not None
            records.append({
                "page": index,
                "image_count": len(page.images),
                "annotation_count": len(annotation_array),
                "annotation_subtypes": annotation_subtypes,
                "has_content_stream": page.get_contents() is not None,
                "native_text_length": len(text),
                "native_text_found": bool(text.strip()),
                "invoice_number_found": invoice_found,
                "charge_found": charge_found,
                "expected_native_text_found": invoice_found and charge_found,
            })
    return records


# Purpose: Inspect PDF page structure.
# Why: Allow the pdf structure inspection workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output and an integer exit code.
# Design: Use the module workflow and report its result.
def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect invoice PDF page structure.")
    parser.add_argument("pdf_path", nargs="?", type=Path, default=DEFAULT_PDF)
    pdf_path = parser.parse_args().pdf_path
    try:
        records = inspect_pdf_structure(pdf_path)
    except (OSError, ValueError, PdfReadError) as error:
        print(f"Error: Could not inspect PDF '{pdf_path}': {error}", file=sys.stderr)
        return 1

    print(f"PDF STRUCTURE INSPECTION\n\nTotal pages: {len(records)}")
    for record in records:
        print(f"\nPage {record['page'] + 1}")
        print(f"Images: {record['image_count']}")
        print(f"Annotations: {record['annotation_count']}")
        print(f"Annotation subtypes: {', '.join(record['annotation_subtypes']) or 'NONE'}")
        print(f"Content stream: {'YES' if record['has_content_stream'] else 'NO'}")
        print(f"Native text characters: {record['native_text_length']}")
        print(f"Native text found: {record['native_text_found']}")
        print(f"Invoice number 13594027 found: {record['invoice_number_found']}")
        print(f"Charge USD $37.50 found: {record['charge_found']}")
        print(f"Expected native text (invoice + charge): {record['expected_native_text_found']}")

    print("\nImage counts cover page.images. Vector drawings and other PDF objects can contain graphical evidence.")
    print("These counts alone do not identify how a visual payment-status stamp is represented.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
