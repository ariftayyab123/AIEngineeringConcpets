"""Enrich copies of sample invoice pages with attributable OCR observations."""

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
import sys
from typing import TypedDict

from langchain_core.documents import Document
from PIL import Image
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .extraction_audit import detect_status_terms
from .pdf_loader import DEFAULT_PDF, load_pdf_pages
from .status_ocr_experiment import DEFAULT_IMAGE_DIRECTORY, inspect_status_images


OCR_HEADER = "\n\n[OCR observation from payment-status image]\n"


class PageOcrObservation(TypedDict):
    document_sha256: str
    page: int
    image_index: int
    image_sha256: str
    engine: str
    raw_text: str


# Native PDF text and image OCR represent different evidence sources. Join
# observations to pages using page identity and keep the original extracted
# text intact, then append the OCR observation with its provenance. Validation
# prevents observations from silently being attached to the wrong page. Return
# new page Documents so the original text remains available for comparison.
def enrich_page_documents(
    pages: list[Document],
    observations: list[PageOcrObservation],
    *,
    pdf_path: Path,
    document_sha256: str,
) -> list[Document]:
    """Copy pages and append raw OCR; the caller must verify image provenance first.

    Require one observation per page, including empty OCR results. Detected words
    describe image text, not independently verified transaction status.
    """
    if not pages:
        raise ValueError("PDF extraction returned no pages.")
    if re.fullmatch(r"[0-9a-f]{64}", document_sha256) is None:
        raise ValueError("Expected a SHA-256 PDF fingerprint.")

    pages_by_index: dict[int, Document] = {}
    for page in pages:
        index = page.metadata.get("page")
        source = page.metadata.get("source")
        if type(index) is not int or index < 0 or index in pages_by_index:
            raise ValueError("Pages must have unique nonnegative integer page indexes.")
        if not isinstance(source, str) or not source.strip() or Path(source).resolve() != pdf_path.resolve():
            raise ValueError(f"Page {index} does not belong to the requested PDF source.")
        if "ocr_enrichment_version" in page.metadata:
            raise ValueError(f"Page {index} has already been OCR-enriched.")
        pages_by_index[index] = page

    observations_by_page: dict[int, PageOcrObservation] = {}
    for observation in observations:
        index = observation["page"]
        if type(index) is not int or index not in pages_by_index:
            raise ValueError("OCR observation references an unknown page.")
        if index in observations_by_page:
            raise ValueError(f"Duplicate OCR observation for page {index}.")
        if observation["document_sha256"] != document_sha256:
            raise ValueError(f"OCR observation for page {index} belongs to a different PDF.")
        if type(observation["image_index"]) is not int or observation["image_index"] < 0:
            raise ValueError("OCR image index must be a nonnegative integer.")
        if re.fullmatch(r"[0-9a-f]{64}", observation["image_sha256"]) is None:
            raise ValueError("Expected a SHA-256 extracted-image fingerprint.")
        if not isinstance(observation["raw_text"], str):
            raise ValueError("OCR raw text must be a string.")
        if not isinstance(observation["engine"], str) or not observation["engine"].strip():
            raise ValueError("OCR engine must be named.")
        observations_by_page[index] = observation

    if set(observations_by_page) != set(pages_by_index):
        raise ValueError("Every page requires an OCR observation, even when OCR returns no text.")

    enriched_pages: list[Document] = []
    for page in pages:
        observation = observations_by_page[page.metadata["page"]]
        raw_text = observation["raw_text"]
        statuses = detect_status_terms(raw_text)
        enriched = page.model_copy(deep=True)
        if raw_text.strip():
            enriched.page_content += OCR_HEADER + raw_text
        enriched.metadata.update({
            "document_sha256": document_sha256,
            "ocr_enrichment_version": 1,
            "ocr_engine": observation["engine"],
            "ocr_image_index": observation["image_index"],
            "ocr_image_sha256": observation["image_sha256"],
            "ocr_raw_text": raw_text,
            "ocr_native_text_length": len(page.page_content),
            "ocr_status_terms": ", ".join(statuses),
            "ocr_status_state": "detected" if len(statuses) == 1 else "ambiguous" if statuses else "not_detected",
        })
        enriched_pages.append(enriched)
    return enriched_pages


# Load the sample PDF and its associated OCR observations, then pass them
# through the enrichment boundary. Source and image fingerprints identify the
# evidence used to reproduce the observation. The returned Documents can enter
# the same splitter and embedding pipeline as native pages.
def load_enriched_sample_pages(
    pdf_path: Path = DEFAULT_PDF,
    image_directory: Path = DEFAULT_IMAGE_DIRECTORY,
) -> tuple[list[Document], list[Document]]:
    """Verify and OCR the sample's four reviewed images; return original and copied pages.

    Image index 1 was visually reviewed for this fixture. This is not automatic
    stamp detection for arbitrary PDFs. Nothing is written to disk or ChromaDB.
    """
    if not pdf_path.is_file():
        raise FileNotFoundError(f"No PDF file found at '{pdf_path}'.")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file: '{pdf_path}'.")
    pdf_bytes = pdf_path.read_bytes()
    document_hash = sha256(pdf_bytes).hexdigest()
    reader = PdfReader(BytesIO(pdf_bytes))
    if len(reader.pages) != 4:
        raise ValueError("This sample experiment requires four pages with reviewed status images.")
    pages = load_pdf_pages(pdf_path)
    if len(pages) != len(reader.pages) or {page.metadata.get("page") for page in pages} != set(range(4)):
        raise ValueError("Extracted page indexes do not match the sample PDF pages.")

    image_hashes: dict[int, str] = {}
    export_hashes: dict[Path, str] = {}
    for index, page in enumerate(reader.pages):
        path = image_directory / f"page_{index:03d}_image_001.png"
        if not path.is_file():
            raise FileNotFoundError(f"Missing status image: '{path}'. Run the image export first.")
        if len(page.images) <= 1:
            raise ValueError(f"Page {index + 1} has no reviewed image at index 1.")
        embedded = page.images[1]
        if embedded.image is None:
            raise ValueError(f"Cannot decode the reviewed image on page {index + 1}.")
        exported_bytes = path.read_bytes()
        with Image.open(BytesIO(exported_bytes)) as exported:
            # Compare pixels: diagnostic PNG encoding can differ from extracted bytes.
            expected_image = embedded.image.convert("RGBA")
            exported_image = exported.convert("RGBA")
            if expected_image.size != exported_image.size or expected_image.tobytes() != exported_image.tobytes():
                raise ValueError(f"Status image does not match PDF page {index + 1}: '{path}'.")
        image_hashes[index] = sha256(embedded.data).hexdigest()
        export_hashes[path] = sha256(exported_bytes).hexdigest()

    results = inspect_status_images(image_directory)
    if sha256(pdf_path.read_bytes()).hexdigest() != document_hash:
        raise ValueError("PDF changed during the enrichment experiment. Rerun with a stable input.")
    if any(sha256(path.read_bytes()).hexdigest() != digest for path, digest in export_hashes.items()):
        raise ValueError("Exported images changed during OCR. Rerun with stable inputs.")
    observations: list[PageOcrObservation] = [
        {
            "document_sha256": document_hash,
            "page": result["page"],
            "image_index": 1,
            "image_sha256": image_hashes[result["page"]],
            "engine": "RapidOCR",
            "raw_text": result["raw_text"],
        }
        for result in results
    ]
    enriched = enrich_page_documents(
        pages, observations, pdf_path=pdf_path, document_sha256=document_hash,
    )
    return pages, enriched


# Purpose: Inspect OCR-enriched sample pages.
# Why: Allow the ocr enrichment workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output and an integer exit code.
# Design: Use the module workflow and report its result.
def main() -> int:
    parser = argparse.ArgumentParser(description="Preview OCR-enriched copies of sample invoice pages.")
    parser.add_argument("pdf_path", nargs="?", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIRECTORY)
    args = parser.parse_args()
    try:
        originals, enriched = load_enriched_sample_pages(args.pdf_path, args.image_dir)
    except (OSError, ValueError, RuntimeError, PdfReadError) as error:
        print(f"Enrichment experiment failed: {error}", file=sys.stderr)
        return 1

    print("PAGE ENRICHMENT PREVIEW\nOriginal Documents retained; enriched copies are in memory.")
    for original, updated in zip(originals, enriched, strict=True):
        print(f"\nPage {original.metadata['page'] + 1} | Source: {original.metadata['source']}")
        print(f"Before: {len(original.page_content)} characters | Status terms: {', '.join(detect_status_terms(original.page_content)) or 'NONE'}")
        print(f"After: {len(updated.page_content)} characters | OCR state: {updated.metadata['ocr_status_state']}")
        print(f"Raw OCR text: {updated.metadata['ocr_raw_text']!r}")
        print(f"OCR status terms: {updated.metadata['ocr_status_terms'] or 'NONE'}")
        print(f"Native text preserved exactly: {updated.page_content[:len(original.page_content)] == original.page_content}")
        print(f"Appended text: {updated.page_content[len(original.page_content):]!r}")
    print("\nOCR status words are observations, not independent payment verification.")
    print("ChromaDB and the production ingestion pipeline were not updated.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
