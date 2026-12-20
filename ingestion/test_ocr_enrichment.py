from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from PIL import Image

from .ocr_enrichment import (
    OCR_HEADER,
    PageOcrObservation,
    enrich_page_documents,
    load_enriched_sample_pages,
)


class PageEnrichmentTests(unittest.TestCase):
    # Purpose: Prepare the test fixtures.
    # Why: Keep the tests independent and repeatable.
    # Input: Test instance or class from unittest.
    # Output: No return value; updates test resources.
    # Design: Run before the test scope.
    def setUp(self) -> None:
        self.pdf_path = Path("data/sample.pdf").resolve()
        self.document_hash = sha256(b"sample PDF").hexdigest()
        self.pages = [
            Document(
                id=f"page-{index}",
                page_content=f"Invoice #13594027\nUSD $37.50\nPage {index}\n  ",
                metadata={"source": str(self.pdf_path), "page": index, "custom": {"labels": ["native"]}},
            )
            for index in range(2)
        ]
        self.observations = [self.observation(0, "paid"), self.observation(1, "UNPAID")]

    # Purpose: Provide the observation helper for this test.
    # Why: Reuse the fixture or simulated operation.
    # Input: page (int), raw_text (str)
    # Output: Return PageOcrObservation.
    # Design: Keep the helper local to the test scenario.
    def observation(self, page: int, raw_text: str) -> PageOcrObservation:
        return {
            "document_sha256": self.document_hash,
            "page": page,
            "image_index": 1,
            "image_sha256": sha256(f"image-{page}".encode()).hexdigest(),
            "engine": "RapidOCR",
            "raw_text": raw_text,
        }

    # Purpose: Provide the enrich helper for this test.
    # Why: Reuse the fixture or simulated operation.
    # Input: observations (list[PageOcrObservation] | None)
    # Output: Return list[Document].
    # Design: Keep the helper local to the test scenario.
    def enrich(self, observations: list[PageOcrObservation] | None = None) -> list[Document]:
        return enrich_page_documents(
            self.pages,
            self.observations if observations is None else observations,
            pdf_path=self.pdf_path,
            document_sha256=self.document_hash,
        )

    # Purpose: Check preserves original text metadata and document identity.
    # Why: Detect a regression in ocr enrichment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_preserves_original_text_metadata_and_document_identity(self) -> None:
        before = deepcopy(self.pages)
        enriched = self.enrich()
        self.assertEqual(self.pages, before)
        for original, updated, observation in zip(self.pages, enriched, self.observations, strict=True):
            self.assertIsNot(original, updated)
            self.assertEqual(updated.id, original.id)
            self.assertEqual(updated.page_content, original.page_content + OCR_HEADER + observation["raw_text"])
            for key, value in original.metadata.items():
                self.assertEqual(updated.metadata[key], value)
            self.assertEqual(updated.metadata["ocr_native_text_length"], len(original.page_content))
            self.assertEqual(updated.metadata["document_sha256"], self.document_hash)
            self.assertEqual(updated.metadata["ocr_image_sha256"], observation["image_sha256"])
            self.assertEqual(updated.metadata["ocr_engine"], "RapidOCR")
        enriched[0].metadata["custom"]["labels"].append("copy only")
        self.assertEqual(self.pages, before)

    # Purpose: Check matches page indexes instead of list positions.
    # Why: Detect a regression in ocr enrichment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_matches_page_indexes_instead_of_list_positions(self) -> None:
        self.pages.reverse()
        enriched = self.enrich()
        self.assertEqual([page.metadata["page"] for page in enriched], [1, 0])
        self.assertEqual([page.metadata["ocr_raw_text"] for page in enriched], ["UNPAID", "paid"])
        self.assertEqual([page.metadata["ocr_status_terms"] for page in enriched], ["UNPAID", "PAID"])

    # Purpose: Check empty unrecognized and ambiguous ocr.
    # Why: Detect a regression in ocr enrichment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_empty_unrecognized_and_ambiguous_ocr(self) -> None:
        for raw_text, state, terms in (
            ("", "not_detected", ""),
            ("  \n", "not_detected", ""),
            ("PREPAID", "not_detected", ""),
            ("UNPAID", "detected", "UNPAID"),
            ("PAID\nREFUNDED", "ambiguous", "PAID, REFUNDED"),
        ):
            with self.subTest(raw_text=raw_text):
                observations = [self.observation(0, raw_text), self.observations[1]]
                updated = self.enrich(observations)[0]
                self.assertEqual(updated.metadata["ocr_status_state"], state)
                self.assertEqual(updated.metadata["ocr_status_terms"], terms)
                self.assertEqual(updated.metadata["ocr_raw_text"], raw_text)
                self.assertEqual(
                    updated.page_content,
                    self.pages[0].page_content + (OCR_HEADER + raw_text if raw_text.strip() else ""),
                )

    # Purpose: Check rejects missing duplicate unknown and wrong document observations.
    # Why: Detect a regression in ocr enrichment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_rejects_missing_duplicate_unknown_and_wrong_document_observations(self) -> None:
        wrong_document = {**self.observations[0], "document_sha256": sha256(b"other PDF").hexdigest()}
        for observations, message in (
            ([], "Every page"),
            ([self.observations[0]], "Every page"),
            ([self.observations[0], self.observations[0]], "Duplicate"),
            ([self.observation(7, "PAID")], "unknown page"),
            ([{**self.observations[0], "page": True}], "unknown page"),
            ([wrong_document, self.observations[1]], "different PDF"),
        ):
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    self.enrich(observations)

    # Purpose: Check rejects invalid pages and repeated enrichment.
    # Why: Detect a regression in ocr enrichment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_rejects_invalid_pages_and_repeated_enrichment(self) -> None:
        for metadata, message in (
            ({"page": -1}, "page indexes"),
            ({"page": True}, "page indexes"),
            ({"page": 1}, "page indexes"),
            ({"source": "data/other.pdf"}, "PDF source"),
            ({"source": ""}, "PDF source"),
            ({"ocr_enrichment_version": 1}, "already been"),
        ):
            with self.subTest(metadata=metadata):
                pages = deepcopy(self.pages)
                pages[0].metadata.update(metadata)
                with self.assertRaisesRegex(ValueError, message):
                    enrich_page_documents(
                        pages, self.observations, pdf_path=self.pdf_path, document_sha256=self.document_hash,
                    )
        with self.assertRaisesRegex(ValueError, "no pages"):
            enrich_page_documents([], [], pdf_path=self.pdf_path, document_sha256=self.document_hash)

    # Purpose: Check rejects invalid observation provenance.
    # Why: Detect a regression in ocr enrichment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_rejects_invalid_observation_provenance(self) -> None:
        for field, value in (
            ("image_index", True), ("image_index", -1),
            ("image_sha256", "invalid"), ("engine", " "), ("raw_text", None),
        ):
            with self.subTest(field=field, value=value):
                observations = deepcopy(self.observations)
                observations[0][field] = value
                with self.assertRaises(ValueError):
                    self.enrich(observations)
        with self.assertRaisesRegex(ValueError, "PDF fingerprint"):
            enrich_page_documents(self.pages, self.observations, pdf_path=self.pdf_path, document_sha256="invalid")


class SampleEnrichmentTests(unittest.TestCase):
    # Purpose: Prepare the test fixtures.
    # Why: Keep the tests independent and repeatable.
    # Input: Test instance or class from unittest.
    # Output: No return value; updates test resources.
    # Design: Run before the test scope.
    def setUp(self) -> None:
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.pdf_path = self.root / "sample.pdf"
        self.pdf_path.write_bytes(b"mock PDF snapshot")
        self.image_dir = self.root / "images"
        self.image_dir.mkdir()
        self.paths: list[Path] = []
        self.pdf_pages = []
        self.documents = []
        self.results = []
        for index, status in enumerate(("PAID", "UNPAID", "REFUNDED", "CANCELLED")):
            image = Image.new("RGBA", (3, 2), (index * 50, 0, 0, 255))
            path = self.image_dir / f"page_{index:03d}_image_001.png"
            image.save(path)
            self.paths.append(path)
            embedded = SimpleNamespace(image=image, data=f"embedded-{index}".encode())
            self.pdf_pages.append(SimpleNamespace(images=[None, embedded]))
            self.documents.append(Document(
                page_content="Invoice #13594027 USD $37.50",
                metadata={"source": str(self.pdf_path), "page": index},
            ))
            self.results.append({"page": index, "image_path": str(path), "raw_text": status, "detected_statuses": []})
        reader_patch = patch("ingestion.ocr_enrichment.PdfReader")
        self.addCleanup(reader_patch.stop)
        self.reader = reader_patch.start()
        self.reader.return_value.pages = self.pdf_pages
        loader_patch = patch("ingestion.ocr_enrichment.load_pdf_pages", return_value=self.documents)
        self.addCleanup(loader_patch.stop)
        self.loader = loader_patch.start()
        ocr_patch = patch("ingestion.ocr_enrichment.inspect_status_images", return_value=self.results)
        self.addCleanup(ocr_patch.stop)
        self.ocr = ocr_patch.start()

    # Purpose: Provide the load helper for this test.
    # Why: Reuse the fixture or simulated operation.
    # Input: No explicit arguments.
    # Output: Return tuple[list[Document], list[Document]].
    # Design: Keep the helper local to the test scenario.
    def load(self) -> tuple[list[Document], list[Document]]:
        return load_enriched_sample_pages(self.pdf_path, self.image_dir)

    # Purpose: Check verifies images and retains inputs without writes.
    # Why: Detect a regression in ocr enrichment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_verifies_images_and_retains_inputs_without_writes(self) -> None:
        before = {path: path.read_bytes() for path in [self.pdf_path, *self.paths]}
        original_documents = deepcopy(self.documents)
        originals, enriched = self.load()
        self.loader.assert_called_once_with(self.pdf_path)
        self.ocr.assert_called_once_with(self.image_dir)
        self.assertEqual(originals, original_documents)
        self.assertEqual([page.metadata["ocr_status_terms"] for page in enriched], ["PAID", "UNPAID", "REFUNDED", "CANCELLED"])
        self.assertEqual(enriched[0].metadata["document_sha256"], sha256(before[self.pdf_path]).hexdigest())
        self.assertEqual(enriched[0].metadata["ocr_image_sha256"], sha256(b"embedded-0").hexdigest())
        self.assertEqual({path: path.read_bytes() for path in before}, before)
        self.assertEqual(set(self.root.rglob("*")), {self.pdf_path, self.image_dir, *self.paths})

    # Purpose: Check rejects missing or swapped images before ocr.
    # Why: Detect a regression in ocr enrichment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_rejects_missing_or_swapped_images_before_ocr(self) -> None:
        self.paths[0].write_bytes(self.paths[1].read_bytes())
        with self.assertRaisesRegex(ValueError, "does not match PDF page 1"):
            self.load()
        self.ocr.assert_not_called()
        self.paths[0].unlink()
        with self.assertRaisesRegex(FileNotFoundError, "Missing status image"):
            self.load()
        self.ocr.assert_not_called()

    # Purpose: Check rejects invalid pdf paths before loading.
    # Why: Detect a regression in ocr enrichment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_rejects_invalid_pdf_paths_before_loading(self) -> None:
        other = self.root / "sample.txt"
        other.touch()
        for path, error in ((self.root / "missing.pdf", FileNotFoundError), (other, ValueError)):
            with self.subTest(path=path):
                with self.assertRaises(error):
                    load_enriched_sample_pages(path, self.image_dir)
        self.reader.assert_not_called()
        self.loader.assert_not_called()
        self.ocr.assert_not_called()

    # Purpose: Check rejects unreviewed page count and incomplete extraction.
    # Why: Detect a regression in ocr enrichment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_rejects_unreviewed_page_count_and_incomplete_extraction(self) -> None:
        self.reader.return_value.pages = self.pdf_pages[:3]
        with self.assertRaisesRegex(ValueError, "requires four pages"):
            self.load()
        self.reader.return_value.pages = self.pdf_pages
        self.loader.return_value = self.documents[:3]
        with self.assertRaisesRegex(ValueError, "page indexes"):
            self.load()
        self.ocr.assert_not_called()

    # Purpose: Check rejects inputs changed during ocr.
    # Why: Detect a regression in ocr enrichment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_rejects_inputs_changed_during_ocr(self) -> None:
        for path, message in ((self.pdf_path, "PDF changed"), (self.paths[0], "images changed")):
            with self.subTest(path=path):
                original_bytes = path.read_bytes()

                # Purpose: Provide the change input helper for this test.
                # Why: Reuse the fixture or simulated operation.
                # Input: _image_directory (Path)
                # Output: Return list.
                # Design: Keep the helper local to the test scenario.
                def change_input(_image_directory: Path) -> list:
                    path.write_bytes(b"changed during OCR")
                    return self.results

                self.ocr.side_effect = change_input
                with self.assertRaisesRegex(ValueError, message):
                    self.load()
                path.write_bytes(original_bytes)


if __name__ == "__main__":
    unittest.main()
