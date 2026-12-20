from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

from .repeatability_experiment import (
    build_report, calculate_conditional_success, calculate_end_to_end_success,
    calculate_request_success, calculate_transport_reliability, import_saved_attempts,
)


class ReliabilityTests(unittest.TestCase):
    # Purpose: Provide the attempt helper for this test.
    # Why: Reuse the fixture or simulated operation.
    # Input: test_id, outcome, number, previous
    # Output: Return the computed result.
    # Design: Keep the helper local to the test scenario.
    def attempt(self, test_id, outcome="passed", number=1, previous=None):
        return {
            "attempt_id": f"r1:{test_id}:a{number}", "round": 1, "test_id": test_id,
            "attempt_number": number, "outcome": outcome, "model": "qwen3.5:4b",
            "is_retry": number > 1, "retry_of": previous,
            "error_type": "ConnectError" if outcome == "transport_error" else None,
            "error_message": "connection refused" if outcome == "transport_error" else None,
            "duration_ms": None, "model_duration_ms": None,
            "source_report": "synthetic", "source_record_index": 0,
            "checks": {},
        }

    # Purpose: Check attempt level denominators include transport errors.
    # Why: Detect a regression in repeatability experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_R01_attempt_level_denominators_include_transport_errors(self):
        attempts = [self.attempt(f"success-{i}") for i in range(18)]
        attempts += [self.attempt(f"error-{i}", "transport_error") for i in range(7)]
        self.assertAlmostEqual(calculate_transport_reliability(attempts), 0.72)
        self.assertAlmostEqual(calculate_conditional_success(attempts), 1.0)
        self.assertAlmostEqual(calculate_end_to_end_success(attempts), 0.72)

    # Purpose: Check evaluation failures completed transport.
    # Why: Detect a regression in repeatability experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_R02_evaluation_failures_completed_transport(self):
        attempts = [self.attempt(f"success-{i}") for i in range(8)]
        attempts += [self.attempt(f"failed-{i}", "evaluation_failed") for i in range(2)]
        self.assertAlmostEqual(calculate_transport_reliability(attempts), 1.0)
        self.assertAlmostEqual(calculate_conditional_success(attempts), 0.8)
        self.assertAlmostEqual(calculate_end_to_end_success(attempts), 0.8)

    # Purpose: Check no attempts returns undefined.
    # Why: Detect a regression in repeatability experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Check the expected condition with assertions.
    def test_R03_no_attempts_returns_undefined(self):
        for metric in (calculate_transport_reliability, calculate_conditional_success, calculate_end_to_end_success, calculate_request_success):
            with self.subTest(metric=metric.__name__):
                self.assertIsNone(metric([]))

    # Purpose: Check all transport failures.
    # Why: Detect a regression in repeatability experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_R04_all_transport_failures(self):
        attempts = [self.attempt("A01", "transport_error")]
        self.assertEqual(calculate_transport_reliability(attempts), 0.0)
        self.assertIsNone(calculate_conditional_success(attempts))
        self.assertEqual(calculate_end_to_end_success(attempts), 0.0)

    # Purpose: Check retry preserves failure and distinct denominators.
    # Why: Detect a regression in repeatability experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_R05_retry_preserves_failure_and_distinct_denominators(self):
        failure = self.attempt("A04", "transport_error")
        success = self.attempt("A04", number=2, previous=failure["attempt_id"])
        attempts = [failure, success]
        before = deepcopy(attempts)
        self.assertEqual(calculate_transport_reliability(attempts), 0.5)
        self.assertEqual(calculate_conditional_success(attempts), 1.0)
        self.assertEqual(calculate_end_to_end_success(attempts), 0.5)
        self.assertEqual(calculate_request_success(attempts), 1.0)
        self.assertEqual(calculate_request_success(attempts, first_attempt_only=True), 0.0)
        self.assertEqual(attempts, before)
        self.assertEqual(attempts[0]["outcome"], "transport_error")

    # Purpose: Check unknown outcomes raise.
    # Why: Detect a regression in repeatability experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_R06_unknown_outcomes_raise(self):
        for metric in (calculate_transport_reliability, calculate_conditional_success, calculate_end_to_end_success, calculate_request_success):
            with self.subTest(metric=metric.__name__):
                with self.assertRaisesRegex(ValueError, "Unknown outcome"):
                    metric([self.attempt("A01", "unknown")])

    # Purpose: Check duplicate missing or incorrect retry relationships raise.
    # Why: Detect a regression in repeatability experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_duplicate_missing_or_incorrect_retry_relationships_raise(self):
        first = self.attempt("A01", "transport_error")
        second = self.attempt("A01", number=2, previous=first["attempt_id"])
        for attempts in (
            [first, first], [second],
            [first, {**second, "retry_of": "unrelated"}],
            [first, {**second, "is_retry": False}],
            [first, {**second, "model": "another-model"}],
            [{**first, "outcome": "passed", "error_type": None, "error_message": None}, second],
        ):
            with self.subTest(attempts=attempts):
                with self.assertRaises(ValueError):
                    calculate_end_to_end_success(attempts)
        self.assertEqual(calculate_request_success([second, first]), 1.0)

    # Purpose: Check invalid durations and boolean numbers raise.
    # Why: Detect a regression in repeatability experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_invalid_durations_and_boolean_numbers_raise(self):
        for field, value in (("duration_ms", -1), ("duration_ms", True), ("duration_ms", float("nan")), ("round", True), ("attempt_number", 0)):
            with self.subTest(field=field, value=value):
                with self.assertRaises(ValueError):
                    calculate_end_to_end_success([{**self.attempt("A01"), field: value}])

    # Purpose: Check same case in different rounds is a different request.
    # Why: Detect a regression in repeatability experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_same_case_in_different_rounds_is_a_different_request(self):
        attempts = [self.attempt("A01"), {**self.attempt("A01", "transport_error"), "round": 2, "attempt_id": "r2:A01:a1"}]
        self.assertEqual(calculate_request_success(attempts), 0.5)


class SavedAttemptImportTests(unittest.TestCase):
    # Purpose: Check archives and successes become linked attempts without edits.
    # Why: Detect a regression in repeatability experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_archives_and_successes_become_linked_attempts_without_edits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            error = {"test": {"id": "A04"}, "passed": False, "checks": {"runtime": {"reason": "ConnectError: connection refused"}}, "messages": []}
            passed = {"test": {"id": "A04"}, "passed": True, "checks": {"answer": {"passed": True}}, "messages": [{"type": "ai", "content": "evidence", "response_metadata": {"model": "qwen3.5:4b", "total_duration": 2_000_000}}]}
            for number in (1, 2, 3):
                (root / f"round_{number}.json").write_text(json.dumps([passed]))
            (root / "round_1_transport_errors.json").write_text(json.dumps([error]))
            (root / "initial_snapshot.json").write_text(json.dumps({"files": {}, "collections": {}}))
            before = {path.name: path.read_bytes() for path in root.iterdir()}
            attempts, _, _ = import_saved_attempts(root, "qwen3.5:4b")
            self.assertEqual(len(attempts), 4)
            self.assertEqual(attempts[1]["retry_of"], attempts[0]["attempt_id"])
            self.assertTrue(attempts[1]["is_retry"])
            self.assertIsNone(attempts[1]["duration_ms"])
            self.assertEqual(attempts[1]["model_duration_ms"], 2.0)
            self.assertEqual(attempts[0]["checks"], error["checks"])
            report = build_report(root, "qwen3.5:4b")
            self.assertEqual(report["metrics"]["end_to_end_attempt_success"], 0.75)
            self.assertEqual(report["metrics"]["final_request_success_after_retry"], 1.0)
            self.assertEqual({path.name: path.read_bytes() for path in root.iterdir()}, before)
            error["checks"]["runtime"]["reason"] = "ReadTimeout: unknown completion state"
            (root / "round_1_transport_errors.json").write_text(json.dumps([error]))
            with self.assertRaisesRegex(ValueError, "Cannot classify"):
                import_saved_attempts(root, "qwen3.5:4b")

    # Purpose: Check evaluation failure retains failed check details.
    # Why: Detect a regression in repeatability experiment.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_evaluation_failure_retains_failed_check_details(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            failed = {
                "test": {"id": "A03"}, "passed": False,
                "checks": {"citation": {"passed": False, "reason": "No supported citation."}},
                "messages": [{"type": "ai", "content": "Uncited answer."}],
            }
            for number in (1, 2, 3):
                (root / f"round_{number}.json").write_text(json.dumps([failed]))
            attempts, _, _ = import_saved_attempts(root, "qwen3.5:4b")
            self.assertEqual(len(attempts), 3)
            self.assertTrue(all(attempt["outcome"] == "evaluation_failed" for attempt in attempts))
            self.assertEqual(attempts[0]["checks"], failed["checks"])
            self.assertEqual(calculate_transport_reliability(attempts), 1.0)
            self.assertEqual(calculate_conditional_success(attempts), 0.0)


if __name__ == "__main__":
    unittest.main()
