from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from .pdf_image_inspection import inspect_pdf_images


class PdfImageInspectionTests(unittest.TestCase):
    # Purpose: Check inspection without export.
    # Why: Detect a regression in pdf image inspection.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_inspection_without_export(self) -> None:
        image_file = SimpleNamespace(
            name="logo.png", data=b"extracted bytes", image=Image.new("RGBA", (10, 5)),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pdf"
            path.touch()
            with patch("ingestion.pdf_image_inspection.PdfReader") as reader:
                reader.return_value.pages = [
                    SimpleNamespace(images=[image_file]), SimpleNamespace(images=[image_file]),
                ]
                records = inspect_pdf_images(path)
            self.assertEqual(list(Path(directory).iterdir()), [path])
        self.assertEqual([record["page"] for record in records], [0, 1])
        details = records[0]["images"][0]
        self.assertEqual(details["size"], (10, 5))
        self.assertEqual(details["mode"], "RGBA")
        self.assertEqual(details["sha256"], sha256(b"extracted bytes").hexdigest())
        self.assertEqual(records[1]["images"][0]["sha256"], details["sha256"])
        self.assertIsNone(details["output_path"])

    # Purpose: Check generated filenames and cmyk export.
    # Why: Detect a regression in pdf image inspection.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_generated_filenames_and_cmyk_export(self) -> None:
        image_file = SimpleNamespace(
            name="../../unsafe.jpg", data=b"source bytes", image=Image.new("CMYK", (10, 5)),
        )
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.pdf"
            path.write_bytes(b"source placeholder")
            output = Path(directory) / "diagnostics"
            with patch("ingestion.pdf_image_inspection.PdfReader") as reader:
                reader.return_value.pages = [SimpleNamespace(images=[image_file])]
                records = inspect_pdf_images(path, output)
            expected = output / "page_000_image_000.png"
            self.assertEqual(list(output.iterdir()), [expected])
            self.assertEqual(records[0]["images"][0]["output_path"], str(expected))
            self.assertEqual(records[0]["images"][0]["mode"], "CMYK")
            with Image.open(expected) as exported:
                self.assertEqual(exported.mode, "RGB")
                self.assertEqual(exported.size, (10, 5))
            self.assertEqual(path.read_bytes(), b"source placeholder")


if __name__ == "__main__":
    unittest.main()
