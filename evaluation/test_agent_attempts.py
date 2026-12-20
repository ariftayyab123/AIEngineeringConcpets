from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import httpx
from langchain_core.messages import AIMessage

from .repeatability_experiment import import_saved_attempts, summarize_attempts
from .live_attempt_runner import classify_runtime_failure
from .run_agent_tool_evaluation import main, run_case_attempts


RUNNER = "evaluation.run_agent_tool_evaluation"
ATTEMPTS = "evaluation.live_attempt_runner"
CASE = {"id": "A04", "question": "What is the membership charge?"}
CHECKS = {"answer": {"passed": True, "reason": "Supported answer."}}


class AgentAttemptTests(unittest.TestCase):
    # Purpose: Prepare the test fixtures.
    # Why: Keep the tests independent and repeatable.
    # Input: Test instance or class from unittest.
    # Output: No return value; updates test resources.
    # Design: Run before the test scope.
    def setUp(self):
        self.agent = Mock()
        self.result = {"messages": [AIMessage(content="Supported answer.")]}

    # Purpose: Check transient failure then success keeps both timed attempts.
    # Why: Detect a regression in agent attempts.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_transient_failure_then_success_keeps_both_timed_attempts(self):
        self.agent.invoke.side_effect = [httpx.ConnectError("connection refused"), self.result]
        with (
            patch(f"{ATTEMPTS}.evaluate_agent_tool_case", return_value=CHECKS) as evaluate,
            patch(f"{ATTEMPTS}.perf_counter", side_effect=[1.0, 1.125, 2.0, 2.25]),
            patch(f"{ATTEMPTS}.sleep") as sleep,
        ):
            report = run_case_attempts(self.agent, CASE, model="qwen3.5:4b")
        first, second = report["attempts"]
        self.assertEqual(first["outcome"], "transport_error")
        self.assertEqual(first["error_type"], "ConnectError")
        self.assertEqual(first["error_module"], "httpx")
        self.assertEqual(first["error_message"], "connection refused")
        self.assertEqual(first["duration_ms"], 125.0)
        self.assertFalse(first["is_retry"])
        self.assertIsNone(first["retry_of"])
        self.assertEqual(second["outcome"], "passed")
        self.assertEqual(second["duration_ms"], 250.0)
        self.assertTrue(second["is_retry"])
        self.assertEqual(second["retry_of"], first["attempt_id"])
        self.assertNotEqual(second["attempt_id"], first["attempt_id"])
        self.assertEqual(self.agent.invoke.call_count, 2)
        evaluate.assert_called_once()
        sleep.assert_called_once_with(1.0)
        summary = summarize_attempts(report["attempts"])
        self.assertEqual(summary["attempt_count"], 2)
        self.assertEqual(summary["logical_request_count"], 1)
        self.assertEqual(summary["metrics"]["end_to_end_attempt_success"], 0.5)
        self.assertEqual(summary["metrics"]["final_request_success_after_retry"], 1.0)

    # Purpose: Check error categories preserve original exception classes and timing.
    # Why: Detect a regression in agent attempts.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_error_categories_preserve_original_exception_classes_and_timing(self):
        for error, outcome, transient in (
            (httpx.ConnectTimeout("connect timed out"), "transport_error", True),
            (httpx.ReadTimeout("read timed out"), "transport_error", True),
            (ConnectionRefusedError("refused"), "transport_error", True),
            (httpx.ConnectError("connection failed"), "transport_error", True),
            (ValueError("bad configuration"), "execution_error", False),
            (httpx.WriteTimeout("not in retry policy"), "transport_error", False),
        ):
            with self.subTest(exception=type(error).__name__):
                self.agent.invoke.side_effect = error
                with (
                    patch(f"{ATTEMPTS}.perf_counter", side_effect=[4.0, 4.5]),
                    patch(f"{ATTEMPTS}.sleep") as sleep,
                ):
                    report = run_case_attempts(self.agent, CASE, model="qwen3.5:4b", max_attempts=1)
                attempt = report["attempts"][0]
                self.assertEqual(attempt["outcome"], outcome)
                self.assertEqual(attempt["error_type"], type(error).__name__)
                self.assertEqual(attempt["is_transient"], transient)
                self.assertEqual(attempt["duration_ms"], 500.0)
                self.assertFalse(report["passed"])
                sleep.assert_not_called()

    # Purpose: Check timeout retry is bounded and never loses failed attempts.
    # Why: Detect a regression in agent attempts.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_timeout_retry_is_bounded_and_never_loses_failed_attempts(self):
        for error in (httpx.ConnectTimeout("connect"), httpx.ReadTimeout("read")):
            with self.subTest(exception=type(error).__name__):
                agent = Mock()
                agent.invoke.side_effect = error
                with patch(f"{ATTEMPTS}.sleep") as sleep:
                    report = run_case_attempts(agent, CASE, model="qwen3.5:4b", max_attempts=3)
                attempts = report["attempts"]
                self.assertEqual(agent.invoke.call_count, 3)
                self.assertEqual(sleep.call_count, 2)
                self.assertEqual([attempt["attempt_number"] for attempt in attempts], [1, 2, 3])
                self.assertEqual(attempts[2]["retry_of"], attempts[1]["attempt_id"])
                self.assertTrue(all(attempt["duration_ms"] >= 0 for attempt in attempts))
                summary = summarize_attempts(attempts)
                self.assertEqual(summary["metrics"]["transport_reliability"], 0.0)
                self.assertIsNone(summary["metrics"]["conditional_success"])

    # Purpose: Check quality failure is not retried.
    # Why: Detect a regression in agent attempts.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_quality_failure_is_not_retried(self):
        self.agent.invoke.return_value = self.result
        checks = {"citation": {"passed": False, "reason": "Missing citation."}}
        with (
            patch(f"{ATTEMPTS}.evaluate_agent_tool_case", return_value=checks),
            patch(f"{ATTEMPTS}.sleep") as sleep,
        ):
            report = run_case_attempts(self.agent, CASE, model="qwen3.5:4b", max_attempts=5)
        self.agent.invoke.assert_called_once()
        sleep.assert_not_called()
        self.assertEqual(report["attempts"][0]["outcome"], "evaluation_failed")
        self.assertEqual(report["checks"], checks)
        self.assertTrue(report["messages"])

    # Purpose: Check unexpected execution and evaluator errors are not retried.
    # Why: Detect a regression in agent attempts.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_unexpected_execution_and_evaluator_errors_are_not_retried(self):
        self.agent.invoke.side_effect = ValueError("bad input")
        with patch(f"{ATTEMPTS}.sleep") as sleep:
            report = run_case_attempts(self.agent, CASE, model="qwen3.5:4b")
        self.agent.invoke.assert_called_once()
        sleep.assert_not_called()
        self.assertEqual(report["attempts"][0]["outcome"], "execution_error")

        self.agent.reset_mock(side_effect=True)
        self.agent.invoke.return_value = self.result
        with patch(f"{ATTEMPTS}.evaluate_agent_tool_case", side_effect=httpx.ConnectError("evaluator bug")):
            report = run_case_attempts(self.agent, CASE, model="qwen3.5:4b")
        self.agent.invoke.assert_called_once()
        attempt = report["attempts"][0]
        self.assertEqual(attempt["outcome"], "execution_error")
        self.assertEqual(attempt["error_type"], "ConnectError")
        self.assertFalse(attempt["is_transient"])
        self.assertTrue(attempt["messages"])

    # Purpose: Check wrapped timeout keeps wrapper type and handles context cycles.
    # Why: Detect a regression in agent attempts.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_wrapped_timeout_keeps_wrapper_type_and_handles_context_cycles(self):
        wrapped = ConnectionError("provider wrapper")
        wrapped.__cause__ = httpx.ReadTimeout("read timed out")
        self.agent.invoke.side_effect = wrapped
        report = run_case_attempts(self.agent, CASE, model="qwen3.5:4b", max_attempts=1)
        self.assertEqual(report["attempts"][0]["outcome"], "transport_error")
        self.assertEqual(report["attempts"][0]["error_type"], "ConnectionError")
        # Ollama suppresses display of the HTTP cause, but retains __context__.
        try:
            try:
                raise httpx.ConnectError("refused")
            except httpx.ConnectError:
                raise ConnectionError("Cannot connect to Ollama") from None
        except ConnectionError as error:
            self.agent.invoke.side_effect = error
            report = run_case_attempts(self.agent, CASE, model="qwen3.5:4b", max_attempts=1)
        self.assertEqual(report["attempts"][0]["outcome"], "transport_error")
        self.assertEqual(report["attempts"][0]["error_type"], "ConnectionError")
        unknown = ValueError("unknown")
        unknown.__context__ = unknown
        self.assertEqual(classify_runtime_failure(unknown), ("execution_error", False))

    # Purpose: Check invalid retry configuration fails before execution.
    # Why: Detect a regression in agent attempts.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_invalid_retry_configuration_fails_before_execution(self):
        for options in (
            {"max_attempts": 0}, {"max_attempts": True}, {"max_attempts": 6},
            {"max_attempts": 1.5}, {"round_number": 0}, {"round_number": True},
            {"retry_delay_seconds": -1}, {"retry_delay_seconds": float("nan")},
            {"retry_delay_seconds": True}, {"retry_delay_seconds": 61},
        ):
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    run_case_attempts(self.agent, CASE, model="qwen3.5:4b", **options)
        self.agent.invoke.assert_not_called()

    # Purpose: Check cli saves both attempts and preserves existing reports.
    # Why: Detect a regression in agent attempts.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_cli_saves_both_attempts_and_preserves_existing_reports(self):
        self.agent.invoke.side_effect = [httpx.ReadTimeout("read timeout"), self.result]
        with TemporaryDirectory() as directory:
            output = Path(directory) / "new_run.json"
            arguments = ["run", "--test", "A04", "--max-attempts", "2", "--output", str(output)]
            with (
                patch("sys.argv", arguments), patch.dict(os.environ, {"LLM_MODEL": "qwen3.5:4b"}),
                patch(f"{RUNNER}.build_invoice_agent", return_value=self.agent) as build,
                patch(f"{ATTEMPTS}.evaluate_agent_tool_case", return_value=CHECKS),
                patch(f"{ATTEMPTS}.sleep"), redirect_stdout(StringIO()),
            ):
                main()
            reports = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(len(reports), 1)
            self.assertEqual(len(reports[0]["attempts"]), 2)
            self.assertTrue(reports[0]["passed"])
            before = output.read_bytes()
            build.reset_mock()
            with (
                patch("sys.argv", arguments),
                patch(f"{RUNNER}.build_invoice_agent") as build,
                patch("sys.stderr", StringIO()), self.assertRaises(SystemExit),
            ):
                main()
            build.assert_not_called()
            self.assertEqual(output.read_bytes(), before)

    # Purpose: Check cli saves failure duration and returns nonzero.
    # Why: Detect a regression in agent attempts.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Require the expected exception for invalid input or state.
    def test_cli_saves_failure_duration_and_returns_nonzero(self):
        self.agent.invoke.side_effect = httpx.ConnectTimeout("no connection")
        with TemporaryDirectory() as directory:
            output = Path(directory) / "failed_run.json"
            with (
                patch("sys.argv", ["run", "--test", "A04", "--max-attempts", "1", "--output", str(output)]),
                patch.dict(os.environ, {"LLM_MODEL": "qwen3.5:4b"}),
                patch(f"{RUNNER}.build_invoice_agent", return_value=self.agent),
                redirect_stdout(StringIO()), self.assertRaises(SystemExit) as raised,
            ):
                main()
            self.assertEqual(raised.exception.code, 1)
            report = json.loads(output.read_text(encoding="utf-8"))[0]
            self.assertFalse(report["passed"])
            self.assertEqual(report["attempts"][0]["outcome"], "transport_error")
            self.assertGreaterEqual(report["attempts"][0]["duration_ms"], 0)

    # Purpose: Check aggregation preserves instrumented retries and durations.
    # Why: Detect a regression in agent attempts.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_aggregation_preserves_instrumented_retries_and_durations(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for round_number in (1, 2, 3):
                agent = Mock()
                agent.invoke.side_effect = [httpx.ReadTimeout("timeout"), self.result]
                with (
                    patch(f"{ATTEMPTS}.evaluate_agent_tool_case", return_value=CHECKS),
                    patch(f"{ATTEMPTS}.sleep"),
                    patch(f"{ATTEMPTS}.perf_counter", side_effect=[1.0, 1.125, 2.0, 2.25]),
                ):
                    report = run_case_attempts(agent, CASE, model="qwen3.5:4b", round_number=round_number)
                (root / f"round_{round_number}.json").write_text(json.dumps([report]), encoding="utf-8")
            attempts, _, _ = import_saved_attempts(root, "qwen3.5:4b")
            self.assertEqual(len(attempts), 6)
            self.assertEqual(attempts[0]["duration_ms"], 125.0)
            self.assertEqual(attempts[1]["duration_ms"], 250.0)
            self.assertEqual(attempts[0]["outcome"], "transport_error")
            self.assertEqual(attempts[0]["error_type"], "ReadTimeout")
            self.assertEqual(attempts[1]["retry_of"], attempts[0]["attempt_id"])
            summary = summarize_attempts(attempts)
            self.assertEqual(summary["logical_request_count"], 3)
            self.assertEqual(summary["outcome_counts"]["transport_error"], 3)
            self.assertEqual(summary["metrics"]["end_to_end_attempt_success"], 0.5)
            self.assertEqual(summary["metrics"]["final_request_success_after_retry"], 1.0)


if __name__ == "__main__":
    unittest.main()
