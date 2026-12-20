from collections import Counter
import json
from pathlib import Path
import unittest

from .generate_financial_benchmark import generate_financial_benchmark


class GeneratorTests(unittest.TestCase):
    # Purpose: Check five document schema matches pilot.
    # Why: Detect a regression in generate financial benchmark.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_five_document_schema_matches_pilot(self):
        path = Path(__file__).with_name("datasets") / "financial_documents_v1.json"
        pilot = json.loads(path.read_text(encoding="utf-8"))
        generated = generate_financial_benchmark(5, 1, 42)
        self.assertEqual(len(generated["documents"]), 5)
        for kind in ("documents", "evidence", "queries"):
            self.assertEqual({frozenset(row) for row in generated[kind]},
                             {frozenset(row) for row in pilot[kind]})

    # Purpose: Check scale and reproducibility.
    # Why: Detect a regression in generate financial benchmark.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_scale_and_reproducibility(self):
        manifest = generate_financial_benchmark(5, 20, 42)
        self.assertEqual(manifest, generate_financial_benchmark(5, 20, 42))
        self.assertNotEqual(manifest["dataset_fingerprint"],
                            generate_financial_benchmark(5, 20, 43)["dataset_fingerprint"])
        documents = manifest["documents"]
        self.assertEqual(list(Counter(doc["tenant_id"] for doc in documents).values()), [20] * 5)
        self.assertEqual(len(manifest["evidence"]), 100)
        self.assertEqual(len(manifest["queries"]), 30)
        shared = [doc["tenant_id"] for doc in documents if doc["invoice_number"] == "INV-2026-001"]
        self.assertEqual(len(set(shared)), 5)
        for query in manifest["queries"]:
            if query["category"] == "semantic_search":
                self.assertGreater(len(query["relevant_document_ids"]), 1)
