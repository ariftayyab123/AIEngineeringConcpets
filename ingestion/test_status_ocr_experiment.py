from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .status_ocr_experiment import inspect_status_images


class StatusOcrExperimentTests(unittest.TestCase):
    # Purpose: Check raw results and status detection.
    # Why: Detect a regression in status ocr experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_raw_results_and_status_detection(self) -> None:
        with TemporaryDirectory() as directory:
            image_dir = Path(directory)
            for page_index in range(4):
                (image_dir / f"page_{page_index:03d}_image_001.png").touch()
            with patch("ingestion.status_ocr_experiment.RapidOCR") as engine_type:
                engine = engine_type.return_value
                engine.side_effect = [
                    ([[[], "paid", 0.95]], 0.01),
                    ([[[], "UNPAID", 0.95]], 0.01),
                    (None, 0.01),
                    ([[[], "PAID", 0.95], [[], "REFUNDED", 0.95]], 0.01),
                ]
                records = inspect_status_images(image_dir)
                engine_type.assert_called_once_with()
                self.assertEqual(engine.call_count, 4)
                self.assertEqual(
                    [call.args[0] for call in engine.call_args_list],
                    [str(image_dir / f"page_{index:03d}_image_001.png") for index in range(4)],
                )
        self.assertEqual([record["page"] for record in records], [0, 1, 2, 3])
        self.assertEqual([record["raw_text"] for record in records], ["paid", "UNPAID", "", "PAID\nREFUNDED"])
        self.assertEqual(
            [record["detected_statuses"] for record in records],
            [["PAID"], ["UNPAID"], [], ["PAID", "REFUNDED"]],
        )

    # Purpose: Check missing image before model initialization.
    # Why: Detect a regression in status ocr experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_missing_image_before_model_initialization(self) -> None:
        with TemporaryDirectory() as directory:
            with patch("ingestion.status_ocr_experiment.RapidOCR") as engine_type:
                with self.assertRaisesRegex(FileNotFoundError, "Missing status image"):
                    inspect_status_images(Path(directory))
                engine_type.assert_not_called()


if __name__ == "__main__":
    unittest.main()
