from contextlib import redirect_stdout
from copy import deepcopy
from hashlib import sha256
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

from langchain_core.documents import Document

from ingestion.ocr_enrichment import enrich_page_documents
from ingestion.text_splitter import CHUNK_SIZE

from .embed_enriched_pdf_chunks import generate_enriched_invoice_records, main
from .embed_pdf_chunks import build_records, embed_page_documents, generate_invoice_records
from .embedding_experiment import MODEL_NAME, VECTOR_DIMENSIONS


class ChunkEmbeddingTests(unittest.TestCase):
    # Purpose: Prepare the test fixtures.
    # Why: Keep the tests independent and repeatable.
    # Input: Test instance or class from unittest.
    # Output: No return value; updates test resources.
    # Design: Run before the test scope.
    def setUp(self) -> None:
        self.pdf_path = Path("data/sample.pdf").resolve()
        self.originals = [
            Document(
                page_content=("Invoice #13594027 Premium Membership - Monthly USD $37.50\n" * 15),
                metadata={"source": str(self.pdf_path), "page": index, "custom": {"labels": ["native"]}},
            )
            for index in range(2)
        ]
        digest = sha256(b"sample PDF").hexdigest()
        observations = [
            {
                "document_sha256": digest,
                "page": index,
                "image_index": 1,
                "image_sha256": sha256(f"image-{index}".encode()).hexdigest(),
                "engine": "RapidOCR",
                "raw_text": status,
            }
            for index, status in enumerate(("PAID", "UNPAID"))
        ]
        self.enriched = enrich_page_documents(
            self.originals, observations, pdf_path=self.pdf_path, document_sha256=digest,
        )
        model_patch = patch("embeddings.embed_pdf_chunks.HuggingFaceEmbeddings")
        self.addCleanup(model_patch.stop)
        self.model_type = model_patch.start()
        self.model = self.model_type.return_value
        self.model.embed_documents.side_effect = lambda texts: [
            [float(index)] * VECTOR_DIMENSIONS for index in range(len(texts))
        ]

    # Purpose: Check enriched text metadata offsets and vectors stay associated.
    # Why: Detect a regression in embed pdf chunks.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_enriched_text_metadata_offsets_and_vectors_stay_associated(self) -> None:
        before_originals = deepcopy(self.originals)
        before_enriched = deepcopy(self.enriched)
        records = embed_page_documents(self.enriched)
        self.assertGreater(len(records), len(self.enriched))
        self.assertEqual(len({record["chunk_id"] for record in records}), len(records))
        self.model_type.assert_called_once_with(model_name=MODEL_NAME, model_kwargs={"device": "cpu"})
        self.model.embed_documents.assert_called_once_with([record["text"] for record in records])
        for number, record in enumerate(records):
            metadata = record["metadata"]
            parent = self.enriched[metadata["page"]]
            self.assertEqual(metadata["source"], "sample.pdf")
            for key, value in parent.metadata.items():
                if key != "source":
                    self.assertEqual(metadata[key], value)
            self.assertLessEqual(len(record["text"]), CHUNK_SIZE)
            start = metadata["start_index"]
            self.assertGreaterEqual(start, 0)
            self.assertEqual(parent.page_content[start:start + len(record["text"])], record["text"])
            self.assertEqual(record["embedding"], [float(number)] * VECTOR_DIMENSIONS)
        records[0]["metadata"]["custom"]["labels"].append("record only")
        self.assertEqual(self.originals, before_originals)
        self.assertEqual(self.enriched, before_enriched)

    # Purpose: Check native pipeline remains native.
    # Why: Detect a regression in embed pdf chunks.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_native_pipeline_remains_native(self) -> None:
        with patch("embeddings.embed_pdf_chunks.load_pdf_pages", return_value=self.originals) as loader:
            count, records = generate_invoice_records()
        loader.assert_called_once()
        self.assertEqual(count, 2)
        self.assertTrue(records)
        self.assertTrue(all("ocr_raw_text" not in record["metadata"] for record in records))

    # Purpose: Check enriched entry point reuses enrichment and shared pipeline.
    # Why: Detect a regression in embed pdf chunks.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_enriched_entry_point_reuses_enrichment_and_shared_pipeline(self) -> None:
        with patch("embeddings.embed_enriched_pdf_chunks.load_enriched_sample_pages") as loader:
            loader.return_value = (self.originals, self.enriched)
            count, records = generate_enriched_invoice_records(self.pdf_path, Path("reviewed-images"))
        loader.assert_called_once_with(self.pdf_path, Path("reviewed-images"))
        self.assertEqual(count, len(self.originals))
        self.assertEqual({record["metadata"]["ocr_status_terms"] for record in records}, {"PAID", "UNPAID"})

    # Purpose: Check report distinguishes page observations from chunk text.
    # Why: Detect a regression in embed pdf chunks.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_report_distinguishes_page_observations_from_chunk_text(self) -> None:
        records = embed_page_documents(self.enriched)
        output = StringIO()
        with patch("embeddings.embed_enriched_pdf_chunks.generate_enriched_invoice_records", return_value=(2, records)):
            with patch("sys.argv", ["embed_enriched_pdf_chunks"]), redirect_stdout(output):
                self.assertEqual(main(), 0)
        report = output.getvalue()
        self.assertIn("Contains OCR text: False", report)
        self.assertIn("Contains OCR text: True", report)
        self.assertIn('"ocr_image_sha256":', report)
        self.assertIn(f"Generated chunks: {len(records)}", report)
        self.assertIn("No records were written to ChromaDB", report)

    # Purpose: Check bad chunks fail before model initialization.
    # Why: Detect a regression in embed pdf chunks.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_bad_chunks_fail_before_model_initialization(self) -> None:
        for chunks, message in (
            ([], "no text chunks"),
            ([Document(page_content="text", metadata={"source": "other.pdf", "page": 0, "start_index": 0})], "traced"),
            ([Document(page_content="wrong", metadata={**self.originals[0].metadata, "start_index": 0})], "source page text"),
            ([Document(page_content=self.originals[0].page_content[:20], metadata={"source": str(self.pdf_path), "page": 0, "start_index": 0})], "metadata"),
            ([Document(page_content="x" * (CHUNK_SIZE + 1), metadata={**self.originals[0].metadata, "start_index": 0})], "at most"),
            ([Document(page_content="text", metadata={**self.originals[0].metadata, "start_index": -1})], "traced"),
        ):
            with self.subTest(message=message):
                with patch("embeddings.embed_pdf_chunks.split_pdf_pages", return_value=chunks):
                    with self.assertRaisesRegex(ValueError, message):
                        embed_page_documents(self.originals)
                self.model_type.assert_not_called()

    # Purpose: Check invalid pages fail before embedding.
    # Why: Detect a regression in embed pdf chunks.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_invalid_pages_fail_before_embedding(self) -> None:
        for pages in ([], [self.originals[0], self.originals[0]], [Document(page_content="text", metadata={})]):
            with self.subTest(pages=pages):
                with self.assertRaises(ValueError):
                    embed_page_documents(pages)
                self.model_type.assert_not_called()

    # Purpose: Check rejects invalid vectors and count mismatches.
    # Why: Detect a regression in embed pdf chunks.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_rejects_invalid_vectors_and_count_mismatches(self) -> None:
        chunk = Document(page_content="text", metadata={"source": "sample.pdf", "page": 0, "start_index": 0})
        for vectors in (
            [], [[0.0] * (VECTOR_DIMENSIONS - 1)],
            [[float("nan")] * VECTOR_DIMENSIONS], [[float("inf")] * VECTOR_DIMENSIONS],
            [[True] * VECTOR_DIMENSIONS], [["0.0"] * VECTOR_DIMENSIONS],
        ):
            with self.subTest(vector_count=len(vectors)):
                with self.assertRaises(ValueError):
                    build_records([chunk], vectors)


if __name__ == "__main__":
    unittest.main()
