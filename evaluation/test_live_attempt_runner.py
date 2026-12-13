from copy import deepcopy
import unittest
from unittest.mock import Mock, patch

import httpx
from langchain_core.messages import AIMessage

from .live_attempt_runner import execute_instrumented_attempt, execute_request_with_retries
from .repeatability_experiment import summarize_attempts


RUNNER = "evaluation.live_attempt_runner"
MODEL = "qwen3.5:4b"
CHECKS = {"answer": {"passed": True, "reason": "Supported answer."}}


class LiveAttemptRunnerTests(unittest.TestCase):
    def setUp(self):
        self.agent = Mock()
        self.agent.invoke.return_value = {"messages": [AIMessage(content="Supported answer.")]}

    def attempt(self, **kwargs):
        return execute_instrumented_attempt("r1:A04", "A04", 1, agent=self.agent, model=MODEL, **kwargs)

    def test_L01_successful_attempt_has_exact_duration_and_reuses_checks(self):
        with (
            patch(f"{RUNNER}.perf_counter", side_effect=[10.0, 10.25]),
            patch(f"{RUNNER}.evaluate_agent_tool_case", return_value=CHECKS) as evaluate,
            patch(f"{RUNNER}.sleep") as sleep,
        ):
            attempt = self.attempt()
        self.assertEqual(attempt["outcome"], "passed")
        self.assertEqual(attempt["request_id"], "r1:A04")
        self.assertEqual(attempt["attempt_id"], "r1:A04:a1")
        self.assertEqual(attempt["duration_ms"], 250.0)
        self.assertIsNone(attempt["error_type"])
        self.agent.invoke.assert_called_once()
        evaluate.assert_called_once()
        sleep.assert_not_called()

    def test_L02_completed_quality_failure_is_recorded(self):
        checks = {"citation": {"passed": False, "reason": "Missing citation."}}
        with patch(f"{RUNNER}.evaluate_agent_tool_case", return_value=checks):
            attempt = self.attempt()
        self.assertEqual(attempt["outcome"], "evaluation_failed")
        self.assertEqual(attempt["checks"], checks)
        self.assertIsNone(attempt["error_type"])
        self.assertGreaterEqual(attempt["duration_ms"], 0)

    def test_L03_refused_connection_and_timeouts_keep_their_exception_type(self):
        for error in (
            httpx.ConnectError("Connection refused"), ConnectionRefusedError("refused"),
            httpx.ConnectTimeout("connect timeout"), httpx.ReadTimeout("read timeout"),
        ):
            with self.subTest(error=type(error).__name__):
                self.agent.invoke.reset_mock()
                self.agent.invoke.side_effect = error
                with patch(f"{RUNNER}.perf_counter", side_effect=[10.0, 10.25]):
                    attempt = self.attempt()
                self.assertEqual(attempt["outcome"], "transport_error")
                self.assertEqual(attempt["error_type"], type(error).__name__)
                self.assertEqual(attempt["error_message"], str(error))
                self.assertEqual(attempt["duration_ms"], 250.0)
                self.agent.invoke.assert_called_once()

    def test_L04_unexpected_exception_is_an_execution_error(self):
        self.agent.invoke.side_effect = RuntimeError("unexpected")
        with patch(f"{RUNNER}.perf_counter", side_effect=[10.0, 10.25]):
            attempt = self.attempt()
        self.assertEqual(attempt["outcome"], "execution_error")
        self.assertEqual(attempt["error_type"], "RuntimeError")
        self.assertFalse(attempt["is_transient"])
        self.assertEqual(attempt["duration_ms"], 250.0)

    def test_L05_coordinator_calls_one_attempt_boundary_for_each_retry(self):
        self.agent.invoke.side_effect = [httpx.ReadTimeout("timeout"), {"messages": [AIMessage(content="answer")]}]
        with (
            patch(f"{RUNNER}.execute_instrumented_attempt", wraps=execute_instrumented_attempt) as execute,
            patch(f"{RUNNER}.evaluate_agent_tool_case", return_value=CHECKS),
            patch(f"{RUNNER}.sleep") as sleep,
        ):
            report = execute_request_with_retries("r1:A04", "A04", agent=self.agent, model=MODEL)
        self.assertEqual([item.args for item in execute.call_args_list], [("r1:A04", "A04", 1), ("r1:A04", "A04", 2)])
        first, second = report["attempts"]
        self.assertEqual(first["outcome"], "transport_error")
        self.assertEqual(second["outcome"], "passed")
        self.assertEqual(second["retry_of"], first["attempt_id"])
        self.assertTrue(report["passed"])
        self.assertEqual(summarize_attempts(report["attempts"])["logical_request_count"], 1)
        sleep.assert_called_once_with(1.0)

    def test_L06_maximum_attempts_stops_the_request(self):
        self.agent.invoke.side_effect = httpx.ConnectError("refused")
        with patch(f"{RUNNER}.sleep") as sleep:
            report = execute_request_with_retries("r1:A04", "A04", 3, agent=self.agent, model=MODEL)
        self.assertEqual(self.agent.invoke.call_count, 3)
        self.assertEqual(len(report["attempts"]), 3)
        self.assertEqual(sleep.call_count, 2)
        self.assertFalse(report["passed"])
        self.assertEqual(report["outcome"], "transport_error")

    def test_L07_quality_failure_never_triggers_retry(self):
        with (
            patch(f"{RUNNER}.evaluate_agent_tool_case", return_value={"answer": {"passed": False}}),
            patch(f"{RUNNER}.sleep") as sleep,
        ):
            report = execute_request_with_retries("r1:A04", "A04", 5, agent=self.agent, model=MODEL)
        self.agent.invoke.assert_called_once()
        sleep.assert_not_called()
        self.assertEqual(report["outcome"], "evaluation_failed")

    def test_L08_attempt_ids_are_unique_and_measured_zero_is_not_unknown(self):
        self.agent.invoke.side_effect = [httpx.ConnectError("refused"), {"messages": [AIMessage(content="answer")]}]
        with (
            patch(f"{RUNNER}.perf_counter", side_effect=[10.0, 10.0, 20.0, 20.25]),
            patch(f"{RUNNER}.evaluate_agent_tool_case", return_value=CHECKS),
            patch(f"{RUNNER}.sleep"),
        ):
            report = execute_request_with_retries("r1:A04", "A04", agent=self.agent, model=MODEL)
        attempts = report["attempts"]
        self.assertEqual(len({attempt["attempt_id"] for attempt in attempts}), 2)
        self.assertEqual([attempt["duration_ms"] for attempt in attempts], [0.0, 250.0])
        self.assertTrue(all(attempt["duration_ms"] is not None for attempt in attempts))

    def test_model_timing_preserves_provider_metadata_and_wall_clock(self):
        for duration, expected in ((5_000_000, 5.0), (0, 0.0), (None, None)):
            with self.subTest(duration=duration):
                metadata = {"model_provider": "ollama", "total_duration": duration}
                self.agent.invoke.return_value = {"messages": [AIMessage(content="answer", response_metadata=metadata)]}
                with (
                    patch(f"{RUNNER}.evaluate_agent_tool_case", return_value=CHECKS),
                    patch(f"{RUNNER}.perf_counter", side_effect=[10.0, 10.25]),
                ):
                    attempt = self.attempt()
                self.assertEqual(attempt["model_duration_ms"], expected)
                self.assertEqual(attempt["duration_ms"], 250.0)
                self.assertEqual(attempt["messages"][0]["response_metadata"], metadata)

    def test_setup_occurs_before_timing_and_only_once_per_request(self):
        events = []
        def clock():
            events.append("clock")
            return 10.0
        with (
            patch(f"{RUNNER}.build_invoice_agent", side_effect=lambda: events.append("setup") or self.agent) as build,
            patch(f"{RUNNER}.perf_counter", side_effect=clock),
            patch(f"{RUNNER}.evaluate_agent_tool_case", return_value=CHECKS),
            patch.dict("os.environ", {"LLM_MODEL": MODEL}),
        ):
            report = execute_request_with_retries("r1:A04", "A04")
        build.assert_called_once()
        self.assertEqual(events, ["setup", "clock", "clock"])
        self.assertEqual(report["attempts"][0]["duration_ms"], 0.0)

    def test_same_case_in_distinct_requests_has_distinct_denominators(self):
        with patch(f"{RUNNER}.evaluate_agent_tool_case", return_value=CHECKS):
            first = self.attempt()
        second = deepcopy(first)
        second.update(request_id="another-request", attempt_id="another-request:a1")
        summary = summarize_attempts([first, second])
        self.assertEqual(summary["logical_request_count"], 2)

    def test_existing_evaluator_is_used_without_mocking_its_checks(self):
        self.agent.invoke.return_value = {"messages": [AIMessage(content="The invoice documents do not contain weather information.")]}
        attempt = execute_instrumented_attempt("r1:A06", "A06", 1, agent=self.agent, model=MODEL)
        self.assertEqual(attempt["outcome"], "passed")
        self.assertIn("out_of_scope", attempt["checks"])


class SingleAttemptContractTests(unittest.TestCase):
    def setUp(self):
        self.agent = Mock()
        self.agent.invoke.return_value = {"messages": [AIMessage(content="Synthetic answer.")]}

    def test_L05_second_attempt_number_does_not_execute_a_first_attempt(self):
        with (
            patch(f"{RUNNER}.evaluate_agent_tool_case", return_value=CHECKS),
            patch(f"{RUNNER}.perf_counter", side_effect=[10.0, 10.25]),
            patch(f"{RUNNER}.sleep") as sleep,
        ):
            record = execute_instrumented_attempt("r1:A04", "A04", 2, agent=self.agent, model=MODEL)
        self.assertEqual(record["attempt_id"], "r1:A04:a2")
        self.assertEqual(record["attempt_number"], 2)
        self.assertEqual(record["duration_ms"], 250.0)
        self.assertTrue(record["is_retry"])
        self.assertEqual(record["retry_of"], "r1:A04:a1")
        self.agent.invoke.assert_called_once()
        sleep.assert_not_called()

    def test_L06_boolean_and_other_invalid_attempt_numbers_fail_before_setup(self):
        for number in (True, False, 0, -1, 1.5, "1"):
            with (
                self.subTest(number=number),
                patch(f"{RUNNER}.build_invoice_agent") as build,
                patch(f"{RUNNER}.perf_counter") as clock,
                self.assertRaisesRegex(ValueError, "attempt_number"),
            ):
                execute_instrumented_attempt("r1:A04", "A04", number)
            build.assert_not_called()
            clock.assert_not_called()

    def test_L07_empty_request_id_fails_before_setup(self):
        for request_id in ("", "   "):
            with (
                self.subTest(request_id=request_id),
                patch(f"{RUNNER}.build_invoice_agent") as build,
                patch(f"{RUNNER}.perf_counter") as clock,
                self.assertRaisesRegex(ValueError, "request_id"),
            ):
                execute_instrumented_attempt(request_id, "A04", 1)
            build.assert_not_called()
            clock.assert_not_called()

    def test_L08_unavailable_model_timing_remains_none(self):
        with (
            patch(f"{RUNNER}.evaluate_agent_tool_case", return_value=CHECKS),
            patch(f"{RUNNER}.perf_counter", side_effect=[10.0, 10.25]),
        ):
            record = execute_instrumented_attempt("r1:A04", "A04", 1, agent=self.agent, model=MODEL)
        self.assertIsNone(record["model_duration_ms"])
        self.assertEqual(record["duration_ms"], 250.0)

    def test_failure_before_evaluation_returns_complete_record_without_retry(self):
        self.agent.invoke.side_effect = httpx.ConnectError("Connection refused")
        with (
            patch(f"{RUNNER}.evaluate_agent_tool_case") as evaluate,
            patch(f"{RUNNER}.perf_counter", side_effect=[10.0, 10.25]),
            patch(f"{RUNNER}.sleep") as sleep,
        ):
            record = execute_instrumented_attempt("r1:A04", "A04", 1, agent=self.agent, model=MODEL)
        self.assertEqual(record["outcome"], "transport_error")
        self.assertEqual(record["duration_ms"], 250.0)
        self.assertEqual(record["error_type"], "ConnectError")
        self.assertEqual(record["error_message"], "Connection refused")
        self.assertEqual(record["attempt_id"], "r1:A04:a1")
        self.assertIsNone(record["model_duration_ms"])
        self.assertEqual(record["messages"], [])
        self.assertFalse(record["checks"]["runtime"]["passed"])
        self.agent.invoke.assert_called_once()
        evaluate.assert_not_called()
        sleep.assert_not_called()

    def test_string_false_from_evaluator_is_an_execution_error(self):
        invalid_checks = {"answer": {"passed": "False", "reason": "Invalid Boolean type"}}
        with (
            patch(f"{RUNNER}.evaluate_agent_tool_case", return_value=invalid_checks),
            patch(f"{RUNNER}.perf_counter", side_effect=[10.0, 10.25]),
        ):
            record = execute_instrumented_attempt("r1:A04", "A04", 1, agent=self.agent, model=MODEL)
        self.assertEqual(record["outcome"], "execution_error")
        self.assertEqual(record["error_type"], "ValueError")
        self.assertIn("answer", record["error_message"])
        self.assertIn("passed", record["error_message"])
        self.assertEqual(record["duration_ms"], 250.0)
        self.assertTrue(record["messages"])
        self.assertFalse(record["is_transient"])
        self.agent.invoke.assert_called_once()

    def test_all_passed_flags_are_validated_even_after_a_failed_check(self):
        for flag in ("False", "True", 0, 1, None):
            with self.subTest(flag=flag):
                agent = Mock()
                agent.invoke.return_value = self.agent.invoke.return_value
                invalid_checks = {
                    "citation": {"passed": False, "reason": "Missing citation."},
                    "answer": {"passed": flag, "reason": "Invalid Boolean type"},
                }
                with (
                    patch(f"{RUNNER}.evaluate_agent_tool_case", return_value=invalid_checks),
                    patch(f"{RUNNER}.sleep") as sleep,
                ):
                    report = execute_request_with_retries("r1:A04", "A04", agent=agent, model=MODEL)
                self.assertEqual(report["outcome"], "execution_error")
                self.assertEqual(len(report["attempts"]), 1)
                self.assertFalse(report["passed"])
                agent.invoke.assert_called_once()
                sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
