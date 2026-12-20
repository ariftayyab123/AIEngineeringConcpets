"""Inspect embedded page images and optionally export diagnostic PNG copies."""

import argparse
from hashlib import sha256
from pathlib import Path
import sys
from typing import TypedDict

from pypdf import PdfReader
from pypdf.errors import PdfReadError


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PDF = PROJECT_ROOT / "data" / "sample.pdf"
DEFAULT_OUTPUT_DIRECTORY = PROJECT_ROOT / "data" / "diagnostics" / "pdf_images"


class ImageDetails(TypedDict):
    index: int
    name: str
    size: tuple[int, int]
    mode: str
    sha256: str
    output_path: str | None


class PageImages(TypedDict):
    page: int
    images: list[ImageDetails]


# Examine images exposed by pypdf for each page, retaining their dimensions and
# byte fingerprints. Generated output names prevent unsafe paths derived from
# embedded image names. Repeated hashes reveal reused bytes, and extracted
# images allow visual inspection before attempting targeted OCR.
def inspect_pdf_images(
    pdf_path: Path, output_directory: Path | None = None
) -> list[PageImages]:
    """Inspect all accessible page images, exporting only when a directory is supplied."""
    if not pdf_path.is_file():
        raise FileNotFoundError(f"No PDF file found at '{pdf_path}'.")
    if pdf_path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file: '{pdf_path}'.")
    if output_directory is not None:
        output_directory.mkdir(parents=True, exist_ok=True)

    records: list[PageImages] = []
    with pdf_path.open("rb") as source:
        reader = PdfReader(source)
        if not reader.pages:
            raise ValueError("PDF contains no pages.")
        for page_index, page in enumerate(reader.pages):
            images: list[ImageDetails] = []
            for image_index, image_file in enumerate(page.images):
                image = image_file.image
                if image is None:
                    raise ValueError(f"Cannot decode image {image_index} on page {page_index + 1}.")
                output_path = None
                if output_directory is not None:
                    # Embedded names are used only as labels, never as output paths.
                    output_path = output_directory / f"page_{page_index:03d}_image_{image_index:03d}.png"
                    # PNG cannot represent CMYK. Preserve the original mode in the report.
                    export_image = image.convert("RGB") if image.mode == "CMYK" else image
                    export_image.save(output_path, format="PNG")
                images.append({
                    "index": image_index,
                    "name": image_file.name,
                    "size": image.size,
                    "mode": image.mode,
                    "sha256": sha256(image_file.data).hexdigest(),
                    "output_path": str(output_path) if output_path is not None else None,
                })
            records.append({"page": page_index, "images": images})
    return records


# Purpose: Inspect and optionally export PDF images.
# Why: Allow the pdf image inspection workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output and an integer exit code.
# Design: Use the module workflow and report its result.
def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect and optionally export embedded PDF images.")
    parser.add_argument("pdf_path", nargs="?", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--export", action="store_true", help="Save diagnostic PNG copies.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    args = parser.parse_args()
    try:
        records = inspect_pdf_images(args.pdf_path, args.output_dir if args.export else None)
    except (OSError, ValueError, PdfReadError, ImportError) as error:
        print(f"Error: Could not inspect/export PDF images: {error}", file=sys.stderr)
        return 1

    print(f"PDF IMAGE INSPECTION\nTotal pages: {len(records)}")
    occurrences: dict[str, list[str]] = {}
    for record in records:
        print(f"\nPage {record['page'] + 1} | Images: {len(record['images'])}")
        for details in record["images"]:
            location = f"Page {record['page'] + 1}, image {details['index'] + 1}"
            occurrences.setdefault(details["sha256"], []).append(location)
            print(f"  Image {details['index'] + 1}: {details['name']!r}")
            print(f"    Dimensions: {details['size'][0]} x {details['size'][1]} pixels")
            print(f"    Mode: {details['mode']}")
            print(f"    SHA-256 of extracted bytes: {details['sha256']}")
            if details["output_path"] is not None:
                print(f"    Export: {details['output_path']}")

    print(f"\nUnique extracted-byte hashes: {len(occurrences)}")
    for digest, locations in occurrences.items():
        print(f"{digest}: {'; '.join(locations)}")
    print("\nHashes compare extracted bytes. Visual review is required to identify stamp content.")
    print("Page images do not cover every visible PDF element.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
