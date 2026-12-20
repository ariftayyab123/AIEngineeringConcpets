import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from uuid import uuid4

import chromadb

from evaluation.generate_financial_benchmark import generate_financial_benchmark
from .store_financial_benchmark import index_financial_benchmark, manifest_fingerprint, verify_index


class FinancialBenchmarkIndexTests(unittest.TestCase):
    # Purpose: Prepare the test fixtures.
    # Why: Keep the tests independent and repeatable.
    # Input: Test instance or class from unittest.
    # Output: No return value; updates test resources.
    # Design: Run before the test scope.
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / "manifest.json"
        self.manifest = generate_financial_benchmark(2, 2, 42)
        self.name = f"financial_benchmark_v{uuid4().int}"
        self.manifest["target_collection"] = self.name
        self.save_manifest()
        self.client = chromadb.EphemeralClient()
        self.enterContext(patch("vectorstore.store_financial_benchmark.chromadb.PersistentClient", return_value=self.client))
        model = self.enterContext(patch("vectorstore.store_financial_benchmark._embedding_model"))
        self.embed = model.return_value.embed_documents
        self.embed.side_effect = lambda texts: [[0.1] * 384 for _ in texts]

    # Purpose: Provide the save manifest helper for this test.
    # Why: Reuse the fixture or simulated operation.
    # Input: No explicit arguments.
    # Output: No return value.
    # Design: Keep the helper local to the test scenario.
    def save_manifest(self):
        self.manifest["dataset_fingerprint"] = manifest_fingerprint(self.manifest)
        self.path.write_text(json.dumps(self.manifest), encoding="utf-8")

    # Purpose: Provide the index helper for this test.
    # Why: Reuse the fixture or simulated operation.
    # Input: No explicit arguments.
    # Output: Return the computed result.
    # Design: Keep the helper local to the test scenario.
    def index(self):
        return index_financial_benchmark(str(self.path), self.name)

    # Purpose: Check complete index is verified and reused.
    # Why: Detect a regression in financial benchmark index.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_I01_I02_I07_complete_index_is_verified_and_reused(self):
        first = self.index()
        self.assertEqual(first, self.index())
        self.embed.assert_called_once()
        self.assertTrue(first["verified"])
        self.assertEqual(first["actual_evidence_count"], len(self.manifest["evidence"]))

    # Purpose: Check existing fingerprint conflict.
    # Why: Detect a regression in financial benchmark index.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_I03_existing_fingerprint_conflict(self):
        self.index()
        self.manifest["seed"] = 123
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            self.index()

    # Purpose: Check invalid dimensions prevent index creation.
    # Why: Detect a regression in financial benchmark index.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_I04_invalid_dimensions_prevent_index_creation(self):
        self.embed.side_effect = lambda texts: [[0.1] * 383 for _ in texts]
        with self.assertRaisesRegex(ValueError, "Invalid benchmark embeddings"):
            self.index()
        self.assertNotIn(self.name, {collection.name for collection in self.client.list_collections()})

    # Purpose: Check missing tenant metadata prevents embedding.
    # Why: Detect a regression in financial benchmark index.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_I05_missing_tenant_metadata_prevents_embedding(self):
        del self.manifest["evidence"][0]["tenant_id"]
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "tenant_id"):
            self.index()
        self.embed.assert_not_called()

    # Purpose: Check partial collection is detected without refilling.
    # Why: Detect a regression in financial benchmark index.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_I06_partial_collection_is_detected_without_refilling(self):
        self.index()
        collection = self.client.get_collection(self.name)
        collection.delete(ids=[self.manifest["evidence"][0]["chunk_id"]])
        with self.assertRaisesRegex(RuntimeError, "Incomplete collection"):
            self.index()
        self.embed.assert_called_once()

    # Purpose: Check changed stored evidence is detected.
    # Why: Detect a regression in financial benchmark index.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_I07_changed_stored_evidence_is_detected(self):
        self.index()
        collection = self.client.get_collection(self.name, embedding_function=None)
        collection.update(ids=[self.manifest["evidence"][0]["chunk_id"]],
                          documents=["Different evidence"], embeddings=[[0.1] * 384])
        with self.assertRaisesRegex(RuntimeError, "read-back"):
            self.index()

    # Purpose: Check protected collections are refused.
    # Why: Detect a regression in financial benchmark index.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_I08_protected_collections_are_refused(self):
        self.name = "financial_benchmark_v1"
        self.manifest["target_collection"] = self.name
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "version 2 or later"):
            self.index()
        self.embed.assert_not_called()

    # Purpose: Provide the stage helper for this test.
    # Why: Reuse the fixture or simulated operation.
    # Input: No explicit arguments.
    # Output: No return value.
    # Design: Keep the helper local to the test scenario.
    def stage(self):
        self.name += "_stage_001"

    # Purpose: Check staged batch failure leaves unverified partial collection.
    # Why: Detect a regression in financial benchmark index.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_staged_batch_failure_leaves_unverified_partial_collection(self):
        self.stage()
        add = chromadb.Collection.add
        calls = 0

        # Purpose: Provide the fail second helper for this test.
        # Why: Reuse the fixture or simulated operation.
        # Input: collection, **kwargs
        # Output: Return the computed result.
        # Design: Keep the helper local to the test scenario.
        def fail_second(collection, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise OSError("simulated batch failure")
            return add(collection, **kwargs)

        with (
            patch("vectorstore.store_financial_benchmark.BATCH_SIZE", 2),
            patch.object(chromadb.Collection, "add", autospec=True, side_effect=fail_second),
            self.assertRaisesRegex(OSError, "simulated"),
        ):
            self.index()
        partial = self.client.get_collection(self.name)
        self.assertEqual(partial.count(), 2)
        self.assertIs(partial.metadata["verified"], False)
        with self.assertRaisesRegex(RuntimeError, "fresh staging name"):
            self.index()
        self.name = self.name.removesuffix("001") + "002"
        self.assertTrue(self.index()["verified"])
        self.assertEqual(partial.count(), 2)

    # Purpose: Check staged paged verification detects same count wrong ids.
    # Why: Detect a regression in financial benchmark index.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_staged_paged_verification_detects_same_count_wrong_ids(self):
        self.stage()
        with patch("vectorstore.store_financial_benchmark.BATCH_SIZE", 2):
            self.assertEqual(self.index(), self.index())
        collection = self.client.get_collection(self.name, embedding_function=None)
        collection.delete(ids=[self.manifest["evidence"][0]["chunk_id"]])
        collection.add(ids=["unexpected"], documents=["Extra"], embeddings=[[0.1] * 384],
                       metadatas=[{"tenant_id": "company_001"}])
        with self.assertRaisesRegex(RuntimeError, "unexpected ID"):
            verify_index(collection, self.manifest)

    # Purpose: Check wrong stored tenant fails verification.
    # Why: Detect a regression in financial benchmark index.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_wrong_stored_tenant_fails_verification(self):
        self.stage()
        self.index()
        collection = self.client.get_collection(self.name, embedding_function=None)
        collection.update(ids=[self.manifest["evidence"][0]["chunk_id"]],
                          metadatas=[{"tenant_id": "company_999"}])
        with self.assertRaisesRegex(RuntimeError, "metadata differs"):
            verify_index(collection, self.manifest)
