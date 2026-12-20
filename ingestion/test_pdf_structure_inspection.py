from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from pypdf.generic import ArrayObject, DecodedStreamObject, DictionaryObject, NameObject, NullObject

from .pdf_structure_inspection import inspect_pdf_structure


class PdfStructureTests(unittest.TestCase):
    # Purpose: Check page objects.
    # Why: Detect a regression in pdf structure inspection.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_page_objects(self) -> None:
        link = DictionaryObject({NameObject("/Subtype"): NameObject("/Link")})
        stamp = Mock()
        stamp.get_object.return_value = {"/Subtype": "/Stamp"}
        indirect_array = Mock()
        indirect_array.get_object.return_value = [stamp]
        text = "Invoice #13594027 USD $37.50\n"
        pages = []
        for annotations in (None, ArrayObject([link]), indirect_array, NullObject()):
            page = Mock()
            page.get.return_value = annotations
            page.images = []
            page.get_contents.return_value = DecodedStreamObject()
            page.extract_text.return_value = text
            pages.append(page)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pdf"
            path.touch()
            with patch("ingestion.pdf_structure_inspection.PdfReader") as reader:
                reader.return_value.pages = pages
                records = inspect_pdf_structure(path)

        self.assertEqual([record["page"] for record in records], [0, 1, 2, 3])
        self.assertEqual([record["annotation_count"] for record in records], [0, 1, 1, 0])
        self.assertEqual([record["annotation_subtypes"] for record in records], [[], ["/Link"], ["/Stamp"], []])
        self.assertTrue(all(record["has_content_stream"] for record in records))
        self.assertTrue(all(record["expected_native_text_found"] for record in records))
        self.assertTrue(all(record["native_text_length"] == len(text) for record in records))

    # Purpose: Check missing content and text.
    # Why: Detect a regression in pdf structure inspection.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_missing_content_and_text(self) -> None:
        page = Mock()
        page.get.return_value = None
        page.images = []
        page.get_contents.return_value = None
        page.extract_text.return_value = None
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pdf"
            path.touch()
            with patch("ingestion.pdf_structure_inspection.PdfReader") as reader:
                reader.return_value.pages = [page]
                record = inspect_pdf_structure(path)[0]
        self.assertFalse(record["has_content_stream"])
        self.assertEqual(record["native_text_length"], 0)
        self.assertFalse(record["expected_native_text_found"])


if __name__ == "__main__":
    unittest.main()
