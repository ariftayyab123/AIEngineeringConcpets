import json
from pathlib import Path
import unittest

from .benchmark_manifest import validate_benchmark_manifest


class BenchmarkManifestTests(unittest.TestCase):
    # Purpose: Prepare the test fixtures.
    # Why: Keep the tests independent and repeatable.
    # Input: Test instance or class from unittest.
    # Output: No return value; updates test resources.
    # Design: Run before the test scope.
    def setUp(self):
        path = Path(__file__).with_name("datasets") / "financial_documents_v1.json"
        self.manifest = json.loads(path.read_text(encoding="utf-8"))

    # Purpose: Provide the validate helper for this test.
    # Why: Reuse the fixture or simulated operation.
    # Input: No explicit arguments.
    # Output: No return value.
    # Design: Keep the helper local to the test scenario.
    def validate(self):
        validate_benchmark_manifest(self.manifest)

    # Purpose: Check valid five document pilot.
    # Why: Detect a regression in benchmark manifest.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_M01_valid_five_document_pilot(self):
        self.assertEqual(len(self.manifest["documents"]), 5)
        self.validate()

    # Purpose: Check duplicate identity.
    # Why: Detect a regression in benchmark manifest.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_M02_duplicate_identity(self):
        self.manifest["documents"].append(self.manifest["documents"][0].copy())
        with self.assertRaisesRegex(ValueError, "Duplicate document"):
            self.validate()

    # Purpose: Check cross tenant invoice number reuse.
    # Why: Detect a regression in benchmark manifest.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_M03_cross_tenant_invoice_number_reuse(self):
        first, second = self.manifest["documents"][:2]
        second["invoice_number"] = first["invoice_number"]
        self.validate()

    # Purpose: Check missing tenant.
    # Why: Detect a regression in benchmark manifest.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_M04_missing_tenant(self):
        del self.manifest["documents"][0]["tenant_id"]
        with self.assertRaisesRegex(ValueError, "tenant_id"):
            self.validate()

    # Purpose: Check invalid amount.
    # Why: Detect a regression in benchmark manifest.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_M05_invalid_amount(self):
        for value in ("12.3.4", "NaN", "-1.00", "1e3", "10.001", 12.30):
            with self.subTest(amount=value):
                self.manifest["documents"][0]["total_amount"] = value
                with self.assertRaisesRegex(ValueError, "total_amount"):
                    self.validate()

    # Purpose: Check unknown document label.
    # Why: Detect a regression in benchmark manifest.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_M06_unknown_document_label(self):
        self.manifest["queries"][0]["relevant_document_ids"] = ["invoice_999"]
        with self.assertRaisesRegex(ValueError, "Relevant document IDs"):
            self.validate()

    # Purpose: Check unauthorized expected document.
    # Why: Detect a regression in benchmark manifest.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_M07_unauthorized_expected_document(self):
        isolation = next(query for query in self.manifest["queries"] if query["category"] == "tenant_isolation")
        self.assertEqual(isolation["relevant_document_ids"], [])
        self.validate()
        isolation["relevant_document_ids"] = [isolation["unauthorized_target"]["document_id"]]
        with self.assertRaisesRegex(ValueError, "authorized tenant"):
            self.validate()

    # Purpose: Check chunk ids cannot collide across tenants.
    # Why: Detect a regression in benchmark manifest.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_chunk_ids_cannot_collide_across_tenants(self):
        first, second = self.manifest["evidence"][:2]
        second["chunk_id"] = first["chunk_id"]
        with self.assertRaisesRegex(ValueError, "Duplicate collection-wide chunk_id"):
            self.validate()

    # Purpose: Check duplicate query id.
    # Why: Detect a regression in benchmark manifest.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_M08_duplicate_query_id(self):
        self.manifest["queries"].append(self.manifest["queries"][0].copy())
        with self.assertRaisesRegex(ValueError, "Duplicate query_id"):
            self.validate()

    # Purpose: Check missing version and mismatched scope.
    # Why: Detect a regression in benchmark manifest.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_missing_version_and_mismatched_scope(self):
        self.manifest["dataset_version"] = ""
        with self.assertRaisesRegex(ValueError, "dataset_version"):
            self.validate()
        self.manifest["dataset_version"] = "1.0"
        self.manifest["queries"][0]["authorized_tenant_id"] = "company_002"
        with self.assertRaisesRegex(ValueError, "authorized test scope"):
            self.validate()

    # Purpose: Check evidence requires a known document and page.
    # Why: Detect a regression in benchmark manifest.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_evidence_requires_a_known_document_and_page(self):
        chunk = self.manifest["evidence"][0]
        chunk["page"] = 1
        with self.assertRaisesRegex(ValueError, "known document and page"):
            self.validate()
        chunk["page"] = 0
        chunk["tenant_id"] = "company_002"
        with self.assertRaisesRegex(ValueError, "known document and page"):
            self.validate()
