import json
from pathlib import Path
import unittest
from unittest.mock import patch

from retrieval.tenant_search import TenantScopeError

from .retrieval_quality import (
    evaluate_document_retrieval, evaluate_tenant_scope, run_pilot, unique_document_ids,
)


class RetrievalQualityTests(unittest.TestCase):
    # Purpose: Check duplicate chunks keep first rank and count once.
    # Why: Detect a regression in retrieval quality.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_duplicate_chunks_keep_first_rank_and_count_once(self):
        score = evaluate_document_retrieval(
            ["invoice_001", "invoice_001", "invoice_006", "invoice_012", "invoice_006"],
            ["invoice_001", "invoice_006", "invoice_009"],
        )
        self.assertEqual(score["ranked_document_ids"], ["invoice_001", "invoice_006", "invoice_012"])
        self.assertAlmostEqual(score["recall"], 2 / 3)
        self.assertAlmostEqual(score["precision"], 2 / 3)
        self.assertIsNone(evaluate_document_retrieval([], ["invoice_009"])["precision"])
        self.assertEqual(evaluate_document_retrieval([], ["invoice_009"])["recall"], 0)
        self.assertEqual(score["duplicate_document_occurrences"], 2)
        self.assertEqual(score["missing_relevant_document_ids"], ["invoice_009"])

    # Purpose: Check unique ids preserve original rank.
    # Why: Detect a regression in retrieval quality.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_unique_ids_preserve_original_rank(self):
        chunks = [{"document_id": item} for item in ("b", "b", "a", "c", "a")]
        self.assertEqual(unique_document_ids(chunks), ["b", "a", "c"])

    # Purpose: Check scope counts wrong and missing tenants separately.
    # Why: Detect a regression in retrieval quality.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_scope_counts_wrong_and_missing_tenants_separately(self):
        report = evaluate_tenant_scope([{"tenant_id": "company_003"}, {}, {"tenant_id": "company_001"}], "company_001")
        self.assertEqual(report, {"wrong_tenant_chunks": 1, "missing_tenant_chunks": 1,
                                  "total_returned_chunks": 3, "passed": False})

    # Purpose: Check missing relevant document scores zero.
    # Why: Detect a regression in retrieval quality.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_missing_relevant_document_scores_zero(self):
        self.assertEqual(evaluate_document_retrieval(["unrelated"], ["expected"])["recall"], 0.0)

    # Purpose: Check empty ground truth makes recall undefined.
    # Why: Detect a regression in retrieval quality.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_empty_ground_truth_makes_recall_undefined(self):
        for returned in ([], ["unrelated"]):
            with self.subTest(returned=returned):
                score = evaluate_document_retrieval(returned, [])
                self.assertIsNone(score["recall"])
                self.assertEqual(score["precision"], 0.0 if returned else None)
                self.assertEqual(score["irrelevant_document_ids"], returned)

    # Purpose: Check pilot separates unauthorized and irrelevant results.
    # Why: Detect a regression in retrieval quality.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_pilot_separates_unauthorized_and_irrelevant_results(self):
        path = Path(__file__).with_name("datasets") / "financial_documents_v1.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        own = {"tenant_id": "company_001", "document_id": "invoice_001", "id": "own-p0"}
        # Scoped IDs can repeat across tenants, so IDs alone cannot detect leakage.
        foreign = {"tenant_id": "company_003", "document_id": "invoice_001", "id": "foreign-p0"}
        with (
            patch("evaluation.retrieval_quality.open_collection"),
            patch("evaluation.retrieval_quality.lookup_tenant_invoice",
                  side_effect=[{"ids": ["own-p0"], "metadatas": [own]}, {"ids": [], "metadatas": []}]),
            patch("evaluation.retrieval_quality.search_tenant_documents", side_effect=[[foreign], [own, foreign]]),
        ):
            report = run_pilot(manifest)
        cases = report["cases"]
        self.assertTrue(cases["Q001"]["exact_pass"])
        self.assertIsNone(cases["Q002"]["semantic_quality"]["recall"])
        self.assertIsNone(cases["Q002"]["semantic_quality"]["precision"])
        self.assertEqual(cases["Q002"]["semantic_outcome"], "security_violation")
        self.assertEqual(cases["Q002"]["semantic_leakage_count"], 1)
        self.assertTrue(cases["Q003"]["exact_pass"])
        self.assertTrue(cases["Q003"]["no_match_success"])
        self.assertEqual(cases["Q003"]["exact_leakage_count"], 0)
        self.assertEqual(cases["Q003"]["semantic_leakage_count"], 1)
        self.assertEqual(cases["Q003"]["semantic_quality"]["irrelevant_document_ids"], ["invoice_001"])
        self.assertEqual(cases["Q003"]["semantic_ranked_document_identities"], [("company_001", "invoice_001")])
        self.assertEqual(report["summary"]["tenant_security_failures"], 2)
        self.assertIsNone(report["summary"]["mean_defined_precision"])
        self.assertIsNone(report["summary"]["mean_defined_recall"])

    # Purpose: Check report averages only defined semantic scores and serializes strict json.
    # Why: Detect a regression in retrieval quality.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_report_averages_only_defined_semantic_scores_and_serializes_strict_json(self):
        path = Path(__file__).with_name("datasets") / "financial_documents_v1.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        own = {"tenant_id": "company_001", "document_id": "invoice_001", "id": "own-p0"}
        with (
            patch("evaluation.retrieval_quality.open_collection"),
            patch("evaluation.retrieval_quality.lookup_tenant_invoice",
                  side_effect=[{"ids": ["own-p0"], "metadatas": [own]}, {"ids": [], "metadatas": []}]),
            patch("evaluation.retrieval_quality.search_tenant_documents", return_value=[own]),
        ):
            report = json.loads(json.dumps(run_pilot(manifest), allow_nan=False))
        self.assertIsNone(report["cases"]["Q003"]["semantic_quality"]["recall"])
        self.assertEqual(report["cases"]["Q001"]["exact_outcome"], "relevant_match")
        self.assertEqual(report["cases"]["Q003"]["exact_outcome"], "no_match_success")
        self.assertEqual(report["cases"]["Q003"]["semantic_outcome"], "irrelevant_result")
        self.assertEqual(report["summary"], {
            "evaluated_queries": 3, "mean_defined_precision": 0.5, "defined_precision_queries": 2,
            "mean_defined_recall": 1.0, "defined_recall_queries": 1,
            "no_match_success_rate": 1, "tenant_security_failures": 0,
        })

    # Purpose: Check blocked violation is distinct from exposure and no match.
    # Why: Detect a regression in retrieval quality.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_blocked_violation_is_distinct_from_exposure_and_no_match(self):
        path = Path(__file__).with_name("datasets") / "financial_documents_v1.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        with (
            patch("evaluation.retrieval_quality.open_collection"),
            patch("evaluation.retrieval_quality.lookup_tenant_invoice", side_effect=TenantScopeError),
            patch("evaluation.retrieval_quality.search_tenant_documents", side_effect=TenantScopeError),
        ):
            isolation = run_pilot(manifest)["cases"]["Q003"]
        self.assertFalse(isolation["no_match_success"])
        for path in ("exact", "semantic"):
            self.assertFalse(isolation[f"{path}_scope"]["passed"])
            self.assertTrue(isolation[f"{path}_scope"]["blocked_violation"])
            self.assertEqual(isolation[f"{path}_outcome"], "security_blocked")
            self.assertEqual(isolation[f"{path}_leakage_count"], 0)

    # Purpose: Check operational error is distinct from a retrieval miss.
    # Why: Detect a regression in retrieval quality.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_operational_error_is_distinct_from_a_retrieval_miss(self):
        path = Path(__file__).with_name("datasets") / "financial_documents_v1.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        own = {"tenant_id": "company_001", "document_id": "invoice_001", "id": "own-p0"}
        with (
            patch("evaluation.retrieval_quality.open_collection"),
            patch("evaluation.retrieval_quality.lookup_tenant_invoice",
                  side_effect=[{"ids": [], "metadatas": []}, {"ids": [], "metadatas": []}]),
            patch("evaluation.retrieval_quality.search_tenant_documents", side_effect=[OSError("offline"), [own]]),
        ):
            report = run_pilot(manifest)
        self.assertEqual(report["cases"]["Q001"]["exact_outcome"], "retrieval_miss")
        self.assertEqual(report["cases"]["Q002"]["semantic_outcome"], "execution_error")
        self.assertIsNone(report["cases"]["Q002"]["semantic_quality"]["recall"])
        self.assertEqual(report["summary"]["tenant_security_failures"], 0)
