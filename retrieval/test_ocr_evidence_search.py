from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
import unittest
from unittest.mock import Mock, patch

from ingestion.ocr_enrichment import OCR_HEADER
from vectorstore.chroma_experiment import COLLECTION_NAME, OCR_COLLECTION_NAME, open_collection, open_invoice_collection

from .ocr_evidence_search import SUPPORTED_STATUSES, search_ocr_status_evidence
from . import ocr_evidence_search as evidence_search


class OcrEvidenceSearchTests(unittest.TestCase):
    # Purpose: Prepare the test fixtures.
    # Why: Keep the tests independent and repeatable.
    # Input: Test instance or class from unittest.
    # Output: No return value; updates test resources.
    # Design: Run before the test scope.
    def setUp(self) -> None:
        self.collection = Mock()
        opener_patch = patch("retrieval.ocr_evidence_search.open_collection", return_value=self.collection)
        self.addCleanup(opener_patch.stop)
        self.open_collection = opener_patch.start()

    # Purpose: Provide the candidate helper for this test.
    # Why: Reuse the fixture or simulated operation.
    # Input: status (str), page (int)
    # Output: Return dict.
    # Design: Keep the helper local to the test scenario.
    def candidate(self, status: str = "PAID", page: int = 0) -> dict:
        return {
            "id": f"sample-p{page}-c2", "text": (OCR_HEADER + status).strip(),
            "metadata": {
                "source": "sample.pdf", "page": page, "start_index": 617,
                "document_sha256": sha256(b"sample PDF").hexdigest(),
                "ocr_engine": "RapidOCR", "ocr_image_index": 1,
                "ocr_image_sha256": sha256(f"image-{page}".encode()).hexdigest(),
                "ocr_raw_text": status, "ocr_status_terms": status,
                "ocr_status_state": "detected", "ocr_enrichment_version": 1,
                "ocr_native_text_length": 615,
            },
        }

    # Purpose: Provide the respond helper for this test.
    # Why: Reuse the fixture or simulated operation.
    # Input: *candidates
    # Output: No return value.
    # Design: Keep the helper local to the test scenario.
    def respond(self, *candidates: dict) -> None:
        self.collection.get.return_value = {
            "ids": [candidate["id"] for candidate in candidates],
            "documents": [candidate["text"] for candidate in candidates],
            "metadatas": [candidate["metadata"] for candidate in candidates],
        }

    # Purpose: Check to O04 pages sources and provenance.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_O01_to_O04_pages_sources_and_provenance(self) -> None:
        for page, status in enumerate(SUPPORTED_STATUSES):
            with self.subTest(case=f"O{page + 1:02d}", status=status):
                candidate = self.candidate(status, page)
                native = {**deepcopy(candidate), "id": f"sample-p{page}-c0", "text": "Invoice #13594027"}
                self.respond(native, candidate)
                records = search_ocr_status_evidence(status)
                self.open_collection.assert_called_with(OCR_COLLECTION_NAME)
                self.collection.get.assert_called_with(
                    where={"ocr_status_terms": {"$eq": status}}, include=["documents", "metadatas"],
                )
                self.assertEqual(len(records), 1)
                record = records[0]
                self.assertEqual(record["page"], page)
                self.assertEqual(record["source"], "sample.pdf")
                self.assertEqual(record["ocr_status"], status)
                self.assertEqual(record["id"], candidate["id"])
                self.assertEqual(record["text"], candidate["text"])
                self.assertEqual(record["metadata"], candidate["metadata"])
                self.assertNotIn("distance", record)
                record["metadata"]["ocr_raw_text"] = "copy only"
                self.assertEqual(candidate["metadata"]["ocr_raw_text"], status)
        self.collection.query.assert_not_called()

    # Purpose: Check paid does not match unpaid or ambiguous text.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_O05_paid_does_not_match_unpaid_or_ambiguous_text(self) -> None:
        for text in (
            (OCR_HEADER + "UNPAID").strip(), (OCR_HEADER + "PREPAID").strip(),
            (OCR_HEADER + "PAID\nUNPAID").strip(), "PAID\n" + OCR_HEADER + "UNPAID",
        ):
            with self.subTest(text=text):
                self.respond({**self.candidate(), "text": text})
                self.assertEqual(search_ocr_status_evidence("PAID"), [])
        self.respond(self.candidate("UNPAID", 1))
        self.assertEqual(search_ocr_status_evidence("PAID"), [])

    # Purpose: Check inherited metadata is not ocr text.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_O06_inherited_metadata_is_not_ocr_text(self) -> None:
        for text in ("Invoice #13594027", "The invoice says PAID", OCR_HEADER.strip(), OCR_HEADER + "unknown"):
            with self.subTest(text=text):
                self.respond({**self.candidate(), "text": text})
                self.assertEqual(search_ocr_status_evidence("PAID"), [])

    # Purpose: Check matching metadata does not override inconsistent ocr text.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_matching_metadata_does_not_override_inconsistent_ocr_text(self) -> None:
        for page, status in enumerate(SUPPORTED_STATUSES):
            other_status = SUPPORTED_STATUSES[(page + 1) % len(SUPPORTED_STATUSES)]
            for case, chunk_observation, raw_text in (
                ("chunk contains another status", other_status, status),
                ("raw OCR contains another status", status, other_status),
                ("same status with different chunk wording", f"{status} stamp", status),
                ("same status with different raw wording", status, f"{status} stamp"),
                ("chunk contains contradictory terms", f"{status}\n{other_status}", status),
            ):
                with self.subTest(status=status, case=case):
                    candidate = self.candidate(status, page)
                    candidate["text"] = (OCR_HEADER + chunk_observation).strip()
                    candidate["metadata"]["ocr_raw_text"] = raw_text
                    self.assertEqual(candidate["metadata"]["ocr_status_terms"], status)
                    self.respond(candidate)
                    self.assertEqual(search_ocr_status_evidence(status), [])

    # Purpose: Check inconsistent candidates do not discard valid evidence.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_inconsistent_candidates_do_not_discard_valid_evidence(self) -> None:
        valid = self.candidate("PAID", 7)
        wrong_text = {**self.candidate(), "id": "wrong-text", "text": (OCR_HEADER + "UNPAID").strip()}
        wrong_raw = self.candidate()
        wrong_raw["id"] = "wrong-raw"
        wrong_raw["metadata"]["ocr_raw_text"] = "UNPAID"
        native = {**self.candidate(), "id": "native-text", "text": "Invoice #13594027"}
        for case, candidates, expected_ids in (
            ("invalid first", [wrong_text, valid], [valid["id"]]),
            ("invalid last", [valid, wrong_text], [valid["id"]]),
            ("mixed response", [wrong_text, native, valid, wrong_raw], [valid["id"]]),
            ("all inconsistent", [wrong_text, native, wrong_raw], []),
        ):
            with self.subTest(case=case):
                self.respond(*deepcopy(candidates))
                before = deepcopy(self.collection.get.return_value)
                records = search_ocr_status_evidence("PAID")
                self.assertEqual([record["id"] for record in records], expected_ids)
                if records:
                    self.assertEqual(records[0]["text"], valid["text"])
                    self.assertEqual(records[0]["source"], valid["metadata"]["source"])
                    self.assertEqual(records[0]["page"], 7)
                    self.assertEqual(records[0]["metadata"], valid["metadata"])
                self.assertEqual(self.collection.get.return_value, before)

    # Purpose: Check consistent ocr observations preserve original text.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_consistent_ocr_observations_preserve_original_text(self) -> None:
        for page, status in enumerate(SUPPORTED_STATUSES):
            with self.subTest(status=status):
                candidate = self.candidate(status, page)
                raw_text = f"  {status.lower()}\nstatus stamp  "
                candidate["metadata"]["ocr_raw_text"] = raw_text
                candidate["text"] = (OCR_HEADER + raw_text).strip()
                self.respond(candidate)
                records = search_ocr_status_evidence(status)
                self.assertEqual(len(records), 1)
                self.assertEqual(records[0]["text"], candidate["text"])
                self.assertEqual(records[0]["metadata"]["ocr_raw_text"], raw_text)
                self.assertEqual(records[0]["ocr_status"], status)

    # Purpose: Check duplicate observation markers reject candidate.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_duplicate_observation_markers_reject_candidate(self) -> None:
        candidate = self.candidate()
        candidate["text"] = (OCR_HEADER + "PAID" + OCR_HEADER + "PAID").strip()
        self.respond(candidate)
        self.assertEqual(search_ocr_status_evidence("PAID"), [])

    # Purpose: Check missing source or invalid page rejects candidate.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_O07_missing_source_or_invalid_page_rejects_candidate(self) -> None:
        for key, value in (("source", None), ("source", " "), ("page", None), ("page", -1), ("page", True), ("page", "0")):
            with self.subTest(key=key, value=value):
                candidate = self.candidate()
                candidate["metadata"][key] = value
                self.respond(candidate)
                self.assertEqual(search_ocr_status_evidence("PAID"), [])
        for key in ("source", "page"):
            candidate = self.candidate()
            del candidate["metadata"][key]
            self.respond(candidate)
            self.assertEqual(search_ocr_status_evidence("PAID"), [])

    # Purpose: Check unsupported status rejected before connection.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_O08_unsupported_status_rejected_before_connection(self) -> None:
        for status in (None, True, {}, [], "", "paid", " PAID ", "PAID UNPAID", "APPROVED", '{"$ne": "PAID"}'):
            with self.subTest(status=status):
                with self.assertRaises(ValueError):
                    search_ocr_status_evidence(status)
        self.open_collection.assert_not_called()
        self.collection.get.assert_not_called()

    # Purpose: Check invalid ocr provenance rejects candidate.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_invalid_ocr_provenance_rejects_candidate(self) -> None:
        for key, value in (
            ("ocr_engine", None), ("ocr_engine", "OtherOCR"),
            ("ocr_image_sha256", ""), ("ocr_image_sha256", "g" * 64),
            ("document_sha256", None), ("document_sha256", "short hash"),
            ("ocr_status_state", "ambiguous"), ("ocr_raw_text", ""),
            ("ocr_raw_text", "UNPAID"), ("ocr_raw_text", "PAID extra text"),
        ):
            with self.subTest(key=key, value=value):
                candidate = self.candidate()
                candidate["metadata"][key] = value
                self.respond(candidate)
                self.assertEqual(search_ocr_status_evidence("PAID"), [])

    # Purpose: Check empty lookup and all invalid candidates.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_empty_lookup_and_all_invalid_candidates(self) -> None:
        self.respond()
        self.assertEqual(search_ocr_status_evidence("PAID"), [])
        for change in ({"id": ""}, {"text": None}, {"metadata": None}):
            self.respond({**self.candidate(), **change})
            self.assertEqual(search_ocr_status_evidence("PAID"), [])

    # Purpose: Check misaligned arrays and duplicate ids raise.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_misaligned_arrays_and_duplicate_ids_raise(self) -> None:
        self.respond(self.candidate())
        for field in ("documents", "metadatas"):
            original = self.collection.get.return_value[field]
            for invalid in (None, []):
                with self.subTest(field=field, invalid=invalid):
                    self.collection.get.return_value[field] = invalid
                    with self.assertRaisesRegex(ValueError, "misaligned"):
                        search_ocr_status_evidence("PAID")
            self.collection.get.return_value[field] = original
        self.respond(self.candidate(), self.candidate())
        with self.assertRaisesRegex(ValueError, "duplicate"):
            search_ocr_status_evidence("PAID")

    # Purpose: Check database errors propagate.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_database_errors_propagate(self) -> None:
        self.collection.get.side_effect = ConnectionError("database unavailable")
        with self.assertRaisesRegex(ConnectionError, "database unavailable"):
            search_ocr_status_evidence("PAID")

    # Purpose: Check does not assume one page per status or one invoice state.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_does_not_assume_one_page_per_status_or_one_invoice_state(self) -> None:
        first, later = self.candidate("PAID", 0), self.candidate("PAID", 7)
        later["metadata"]["document_sha256"] = sha256(b"different document snapshot").hexdigest()
        self.respond(later, first)
        records = search_ocr_status_evidence("PAID")
        self.assertEqual([record["page"] for record in records], [0, 7])
        self.assertEqual(records[1]["metadata"]["document_sha256"], later["metadata"]["document_sha256"])

    # Purpose: Release the test resources.
    # Why: Keep the tests independent and repeatable.
    # Input: Test instance or class from unittest.
    # Output: No return value; updates test resources.
    # Design: Run after the test scope.
    def tearDown(self) -> None:
        for operation in ("add", "upsert", "update", "delete", "modify"):
            getattr(self.collection, operation).assert_not_called()
        self.collection.query.assert_not_called()


class ExistingCollectionConnectionTests(unittest.TestCase):
    # Purpose: Check opens existing collections without creating them.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_opens_existing_collections_without_creating_them(self) -> None:
        with patch("vectorstore.chroma_experiment.chromadb.PersistentClient") as client_type:
            client = client_type.return_value
            open_collection(OCR_COLLECTION_NAME)
            client.get_collection.assert_called_with(name=OCR_COLLECTION_NAME, embedding_function=None)
            open_invoice_collection()
            client.get_collection.assert_called_with(name=COLLECTION_NAME, embedding_function=None)
            client.create_collection.assert_not_called()
            client.get_or_create_collection.assert_not_called()


class OcrEvidenceCliTests(unittest.TestCase):
    # Purpose: Check no arguments checks all four statuses.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_no_arguments_checks_all_four_statuses(self) -> None:
        with (
            patch("sys.argv", ["ocr_evidence_search"]),
            patch.object(evidence_search, "search_ocr_status_evidence", return_value=[]) as search,
            redirect_stdout(StringIO()) as output,
        ):
            evidence_search.main()
        self.assertEqual([call.args for call in search.call_args_list], [(status,) for status in SUPPORTED_STATUSES])
        self.assertEqual(output.getvalue().count("Validated evidence records: 0"), 4)

    # Purpose: Check explicit status only queries that status.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_explicit_status_only_queries_that_status(self) -> None:
        with (
            patch("sys.argv", ["ocr_evidence_search", "UNPAID"]),
            patch.object(evidence_search, "search_ocr_status_evidence", return_value=[]) as search,
            redirect_stdout(StringIO()),
        ):
            evidence_search.main()
        search.assert_called_once_with("UNPAID")

    # Purpose: Check invalid cli status stops before lookup.
    # Why: Detect a regression in ocr evidence search.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_invalid_cli_status_stops_before_lookup(self) -> None:
        with (
            patch("sys.argv", ["ocr_evidence_search", "UNKNOWN"]),
            patch.object(evidence_search, "search_ocr_status_evidence") as search,
            redirect_stderr(StringIO()),
        ):
            with self.assertRaises(SystemExit) as error:
                evidence_search.main()
        self.assertEqual(error.exception.code, 2)
        search.assert_not_called()


if __name__ == "__main__":
    unittest.main()
