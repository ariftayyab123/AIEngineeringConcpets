"""Run local OCR on the four manually identified payment-status images."""

import argparse
from pathlib import Path
import sys
from typing import TypedDict

from rapidocr_onnxruntime import RapidOCR

from .extraction_audit import detect_status_terms


DEFAULT_IMAGE_DIRECTORY = Path(__file__).resolve().parents[1] / "data" / "diagnostics" / "pdf_images"


class StatusOcrResult(TypedDict):
    page: int
    image_path: str
    raw_text: str
    detected_statuses: list[str]


# Run the existing OCR engine on the extracted status images. Record raw
# recognized text and detected whole-word status terms together with page/image
# provenance. The observed status is tied to one image and does not prove a
# final invoice-wide payment state.
def inspect_status_images(image_directory: Path) -> list[StatusOcrResult]:
    """OCR the reviewed image at index 1 on each of the sample's four pages."""
    paths = [image_directory / f"page_{index:03d}_image_001.png" for index in range(4)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing status image: '{path}'. Run the image export first.")

    engine = RapidOCR()
    records: list[StatusOcrResult] = []
    for page_index, path in enumerate(paths):
        result, _ = engine(str(path))
        raw_text = "\n".join(item[1] for item in result) if result else ""
        records.append({
            "page": page_index,
            "image_path": str(path),
            "raw_text": raw_text,
            "detected_statuses": detect_status_terms(raw_text),
        })
    return records


# Purpose: Run OCR on the reviewed image files.
# Why: Allow the status ocr experiment workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output and an integer exit code.
# Design: Use the module workflow and report its result.
def main() -> int:
    parser = argparse.ArgumentParser(description="OCR the four extracted invoice status images.")
    parser.add_argument("--image-dir", type=Path, default=DEFAULT_IMAGE_DIRECTORY)
    args = parser.parse_args()
    try:
        records = inspect_status_images(args.image_dir)
    except (OSError, ValueError, RuntimeError) as error:
        print(f"OCR experiment failed: {error}", file=sys.stderr)
        return 1

    print("TARGETED PAYMENT-STATUS OCR\nEngine: RapidOCR (local)")
    for record in records:
        statuses = record["detected_statuses"]
        print(f"\nPage {record['page'] + 1}")
        print(f"Image: {record['image_path']}")
        print(f"Raw OCR text: {record['raw_text']!r}")
        if len(statuses) == 1:
            print(f"Detected status: {statuses[0]}")
        elif statuses:
            print(f"Detected status: AMBIGUOUS ({', '.join(statuses)})")
        else:
            print("Detected status: NOT DETECTED")
    print("\nStatus words are OCR observations from the reviewed images and require validation before ingestion.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
