from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from embeddings.embed_pdf_chunks import ChunkRecord
from embeddings.embedding_experiment import MODEL_NAME, VECTOR_DIMENSIONS
from ingestion.ocr_enrichment import OCR_HEADER

from .chroma_experiment import COLLECTION_NAME
from .store_enriched_invoice_records import (
    EXPECTED_PAGE_STATUSES,
    OCR_COLLECTION_NAME,
    collection_fingerprint,
    read_records,
    records_digest,
    store_enriched_invoice_records,
    validate_enriched_records,
)
from .verify_enriched_invoice_records import verify_enriched_invoice_records


class EnrichedStorageTests(unittest.TestCase):
    # Purpose: Prepare the test fixtures.
    # Why: Keep the tests independent and repeatable.
    # Input: Test instance or class from unittest.
    # Output: No return value; updates test resources.
    # Design: Run before the test scope.
    def setUp(self) -> None:
        self.document_hash = sha256(b"sample PDF").hexdigest()
        self.baseline_hash = sha256(b"baseline snapshot").hexdigest()
        self.records: list[ChunkRecord] = []
        for page, status in EXPECTED_PAGE_STATUSES.items():
            for chunk, start in enumerate((0, 384, 617)):
                self.records.append({
                    "chunk_id": f"sample-p{page}-c{chunk}",
                    "text": (OCR_HEADER + status).strip() if chunk == 2 else f"native page {page}, chunk {chunk}",
                    "embedding": [float(page + chunk)] * VECTOR_DIMENSIONS,
                    "metadata": {
                        "source": "sample.pdf", "page": page, "start_index": start,
                        "document_sha256": self.document_hash,
                        "ocr_enrichment_version": 1, "ocr_engine": "RapidOCR", "ocr_image_index": 1,
                        "ocr_image_sha256": sha256(f"image-{page}".encode()).hexdigest(),
                        "ocr_raw_text": status, "ocr_native_text_length": 615,
                        "ocr_status_terms": status, "ocr_status_state": "detected",
                    },
                })
        self.client = MagicMock()
        self.baseline = MagicMock(name="baseline")
        self.baseline.count.return_value = 8
        self.baseline.configuration = {"hnsw": {"space": "l2"}, "embedding_function": None}
        self.baseline.metadata = None
        self.collection = MagicMock(name="candidate")
        self.collection.name = OCR_COLLECTION_NAME
        self.collection.count.return_value = 12
        self.collection.configuration = {"hnsw": {"space": "l2"}, "embedding_function": None}
        self.collection.get.return_value = {
            "ids": [record["chunk_id"] for record in self.records],
            "documents": [record["text"] for record in self.records],
            "metadatas": [dict(record["metadata"]) for record in self.records],
            "embeddings": np.asarray([record["embedding"] for record in self.records], dtype=np.float32),
        }
        self.collection.metadata = {
            "document_sha256": self.document_hash, "embedding_model": MODEL_NAME,
            "expected_records": 12, "records_sha256": records_digest(self.records),
            "baseline_collection": COLLECTION_NAME, "baseline_sha256": self.baseline_hash,
        }
        self.client.get_collection.side_effect = lambda name, **kwargs: self.baseline if name == COLLECTION_NAME else self.collection
        self.client.list_collections.return_value = [SimpleNamespace(name=COLLECTION_NAME)]
        self.client.create_collection.return_value = self.collection

    # Purpose: Check record validation and order independent fingerprint.
    # Why: Detect a regression in enriched invoice records.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_record_validation_and_order_independent_fingerprint(self) -> None:
        validate_enriched_records(self.records, self.document_hash)
        self.assertEqual(records_digest(self.records), records_digest(list(reversed(self.records))))
        stored = read_records(self.collection)
        self.assertEqual(records_digest(stored), records_digest(self.records))
        for field in ("text", "metadata", "embedding"):
            records = deepcopy(self.records)
            if field == "text":
                records[0][field] += " changed"
            elif field == "metadata":
                records[0][field]["ocr_engine"] = "different engine"
            else:
                records[0][field][0] = 0.25
            with self.subTest(field=field):
                self.assertNotEqual(records_digest(records), records_digest(self.records))

    # Purpose: Check invalid records are rejected.
    # Why: Detect a regression in enriched invoice records.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_invalid_records_are_rejected(self) -> None:
        for field, value in (
            ("embedding", [0.0] * 383), ("embedding", [float("nan")] * 384),
            ("embedding", [True] * 384), ("text", ""),
        ):
            with self.subTest(field=field, value_type=type(value)):
                records = deepcopy(self.records)
                records[0][field] = value
                with self.assertRaises(ValueError):
                    validate_enriched_records(records, self.document_hash)
        for key, value in (
            ("page", True), ("source", "other.pdf"), ("start_index", -1),
            ("ocr_image_sha256", "invalid"), ("document_sha256", "wrong PDF"),
            ("ocr_raw_text", "UNPAID"), ("ocr_status_state", "ambiguous"),
            ("custom", {"nested": "not a scalar"}),
        ):
            with self.subTest(key=key):
                records = deepcopy(self.records)
                records[0]["metadata"][key] = value
                with self.assertRaises(ValueError):
                    validate_enriched_records(records, self.document_hash)
        for records in (self.records[:-1], [self.records[0]] * 12):
            with self.assertRaises(ValueError):
                validate_enriched_records(records, self.document_hash)
        records = deepcopy(self.records)
        records[2]["text"] = "native text without OCR"
        with self.assertRaisesRegex(ValueError, "attributed OCR text"):
            validate_enriched_records(records, self.document_hash)

    # Purpose: Check fingerprint covers baseline configuration.
    # Why: Detect a regression in enriched invoice records.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_fingerprint_covers_baseline_configuration(self) -> None:
        before = collection_fingerprint(self.collection)
        self.collection.configuration = {"hnsw": {"space": "cosine"}}
        self.assertNotEqual(before, collection_fingerprint(self.collection))

    # Purpose: Check creates only the new collection and preserves arrays.
    # Why: Detect a regression in enriched invoice records.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_creates_only_the_new_collection_and_preserves_arrays(self) -> None:
        with (
            patch("vectorstore.store_enriched_invoice_records.chromadb.PersistentClient", return_value=self.client),
            patch("vectorstore.store_enriched_invoice_records.DEFAULT_PDF", new=SimpleNamespace(read_bytes=lambda: b"sample PDF")),
            patch("vectorstore.store_enriched_invoice_records.collection_fingerprint", return_value=self.baseline_hash),
            patch("embeddings.embed_enriched_pdf_chunks.generate_enriched_invoice_records", return_value=(4, self.records)) as generate,
        ):
            result = store_enriched_invoice_records()
        generate.assert_called_once_with()
        self.assertIs(result, self.collection)
        arguments = self.client.create_collection.call_args.kwargs
        self.assertEqual(arguments["name"], OCR_COLLECTION_NAME)
        self.assertIsNone(arguments["embedding_function"])
        self.assertEqual(arguments["configuration"], {"hnsw": {"space": "l2"}})
        self.assertEqual(arguments["metadata"]["records_sha256"], records_digest(self.records))
        self.collection.add.assert_called_once_with(
            ids=[record["chunk_id"] for record in self.records],
            documents=[record["text"] for record in self.records],
            embeddings=[record["embedding"] for record in self.records],
            metadatas=[dict(record["metadata"]) for record in self.records],
        )
        for operation in ("add", "upsert", "update", "delete", "modify"):
            getattr(self.baseline, operation).assert_not_called()

    # Purpose: Check existing destination stops before embedding or writes.
    # Why: Detect a regression in enriched invoice records.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_existing_destination_stops_before_embedding_or_writes(self) -> None:
        self.client.list_collections.return_value.append(SimpleNamespace(name=OCR_COLLECTION_NAME))
        with (
            patch("vectorstore.store_enriched_invoice_records.chromadb.PersistentClient", return_value=self.client),
            patch("vectorstore.store_enriched_invoice_records.collection_fingerprint", return_value=self.baseline_hash),
            patch("embeddings.embed_enriched_pdf_chunks.generate_enriched_invoice_records") as generate,
        ):
            with self.assertRaisesRegex(ValueError, "already exists"):
                store_enriched_invoice_records()
        generate.assert_not_called()
        self.client.create_collection.assert_not_called()
        self.collection.add.assert_not_called()

    # Purpose: Check invalid prepared records stop before collection creation.
    # Why: Detect a regression in enriched invoice records.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_invalid_prepared_records_stop_before_collection_creation(self) -> None:
        with (
            patch("vectorstore.store_enriched_invoice_records.chromadb.PersistentClient", return_value=self.client),
            patch("vectorstore.store_enriched_invoice_records.DEFAULT_PDF", new=SimpleNamespace(read_bytes=lambda: b"sample PDF")),
            patch("vectorstore.store_enriched_invoice_records.collection_fingerprint", return_value=self.baseline_hash),
            patch("embeddings.embed_enriched_pdf_chunks.generate_enriched_invoice_records", return_value=(4, self.records[:-1])),
        ):
            with self.assertRaisesRegex(ValueError, "12 unique"):
                store_enriched_invoice_records()
        self.client.create_collection.assert_not_called()

    # Purpose: Check reopen checks persisted manifest and baseline.
    # Why: Detect a regression in enriched invoice records.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_reopen_checks_persisted_manifest_and_baseline(self) -> None:
        with (
            patch("vectorstore.verify_enriched_invoice_records.chromadb.PersistentClient", return_value=self.client),
            patch("vectorstore.verify_enriched_invoice_records.DEFAULT_PDF", new=SimpleNamespace(read_bytes=lambda: b"sample PDF")),
            patch("vectorstore.verify_enriched_invoice_records.collection_fingerprint", return_value=self.baseline_hash),
        ):
            records = verify_enriched_invoice_records()
        self.assertEqual(records_digest(records), records_digest(self.records))
        self.client.create_collection.assert_not_called()
        self.collection.add.assert_not_called()
        self.assertEqual(
            self.client.get_collection.call_args_list[0].kwargs,
            {"name": OCR_COLLECTION_NAME, "embedding_function": None},
        )

    # Purpose: Check reopen rejects modified data or baseline.
    # Why: Detect a regression in enriched invoice records.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_reopen_rejects_modified_data_or_baseline(self) -> None:
        with (
            patch("vectorstore.verify_enriched_invoice_records.chromadb.PersistentClient", return_value=self.client),
            patch("vectorstore.verify_enriched_invoice_records.DEFAULT_PDF", new=SimpleNamespace(read_bytes=lambda: b"sample PDF")),
            patch("vectorstore.verify_enriched_invoice_records.collection_fingerprint", return_value="changed baseline"),
        ):
            with self.assertRaisesRegex(ValueError, "Baseline invoice_chunks"):
                verify_enriched_invoice_records()
        self.collection.get.return_value["documents"][0] += " changed"
        with (
            patch("vectorstore.verify_enriched_invoice_records.chromadb.PersistentClient", return_value=self.client),
            patch("vectorstore.verify_enriched_invoice_records.DEFAULT_PDF", new=SimpleNamespace(read_bytes=lambda: b"sample PDF")),
        ):
            with self.assertRaisesRegex(ValueError, "changed since insertion"):
                verify_enriched_invoice_records()


if __name__ == "__main__":
    unittest.main()
