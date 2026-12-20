import unittest
from unittest.mock import Mock, patch
from uuid import uuid4

from langchain_core.messages import AIMessage

from .agent_latency_profiler import AgentLatencyProfiler
from .live_attempt_runner import execute_instrumented_attempt


CLOCK = "evaluation.agent_latency_profiler.perf_counter"
RUNNER = "evaluation.live_attempt_runner"


class AgentLatencyProfilerTests(unittest.TestCase):
    # Purpose: Check model duration and duplicate start.
    # Why: Detect a regression in agent latency profiler.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_model_duration_and_duplicate_start(self):
        profiler = AgentLatencyProfiler("qwen3.5:4b")
        run, parent = uuid4(), uuid4()
        with patch(CLOCK, side_effect=[10.0, 10.25]):
            profiler.on_chat_model_start(None, [], run_id=run, parent_run_id=parent)
            profiler.on_llm_start(None, [], run_id=run)
            profiler.on_llm_end(None, run_id=run)
        event, = profiler.events
        self.assertEqual(event["duration_ms"], 250)
        self.assertEqual(event["parent_run_id"], str(parent))
        self.assertEqual(event["name"], "qwen3.5:4b")

    # Purpose: Check tool duration and name.
    # Why: Detect a regression in agent latency profiler.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_tool_duration_and_name(self):
        profiler = AgentLatencyProfiler()
        run = uuid4()
        with patch(CLOCK, side_effect=[20.0, 20.1]):
            profiler.on_tool_start({"name": "search_invoices"}, "", run_id=run)
            profiler.on_tool_end(None, run_id=run)
        event, = profiler.events
        self.assertAlmostEqual(event["duration_ms"], 100)
        self.assertEqual(event["name"], "search_invoices")
        self.assertEqual(event["outcome"], "completed")

    # Purpose: Check overlapping runs keep independent durations.
    # Why: Detect a regression in agent latency profiler.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_overlapping_runs_keep_independent_durations(self):
        profiler = AgentLatencyProfiler()
        first, second = uuid4(), uuid4()
        with patch(CLOCK, side_effect=[1.0, 1.25, 1.5, 2.0]):
            profiler.on_llm_start(None, [], run_id=first)
            profiler.on_tool_start(None, "", run_id=second, name="lookup")
            profiler.on_llm_end(None, run_id=first)
            profiler.on_tool_end(None, run_id=second)
        self.assertEqual({event["run_id"]: event["duration_ms"] for event in profiler.events},
                         {str(first): 500, str(second): 750})

    # Purpose: Check model and tool errors retain durations.
    # Why: Detect a regression in agent latency profiler.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_model_and_tool_errors_retain_durations(self):
        for component in ("llm", "tool"):
            with self.subTest(component=component), patch(CLOCK, side_effect=[1.0, 1.25]):
                profiler = AgentLatencyProfiler()
                run = uuid4()
                getattr(profiler, f"on_{component}_start")(None, None, run_id=run)
                getattr(profiler, f"on_{component}_error")(ValueError("failure"), run_id=run)
                event, = profiler.events
                self.assertEqual(event["outcome"], "failed")
                self.assertEqual(event["error_type"], "ValueError")
                self.assertEqual(event["duration_ms"], 250)

    # Purpose: Check unmatched completion is ignored.
    # Why: Detect a regression in agent latency profiler.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_unmatched_completion_is_ignored(self):
        profiler = AgentLatencyProfiler()
        with patch(CLOCK) as clock:
            profiler.on_tool_end(None, run_id=uuid4())
        clock.assert_not_called()
        self.assertEqual(profiler.events, [])

    # Purpose: Check attempt records separate durations and passes callback.
    # Why: Detect a regression in agent latency profiler.
    # Input: Test data and fixtures supplied by the test.
    # Output: Test assertion results; a failed assertion fails the test.
    # Design: Compare actual results with the expected values.
    def test_attempt_records_separate_durations_and_passes_callback(self):
        agent = Mock()
        agent.invoke.return_value = {"messages": [AIMessage(content="synthetic")]}
        with (
            patch(f"{RUNNER}.perf_counter", side_effect=[0.0, 1.0, 1.125, 1.25, 1.5, 2.0]),
            patch(f"{RUNNER}.evaluate_agent_tool_case", return_value={"answer": {"passed": True, "reason": "OK"}}),
        ):
            record = execute_instrumented_attempt("r1:A04", "A04", 1, agent=agent, model="mock", profile=True)
        config = agent.invoke.call_args.kwargs["config"]
        self.assertIsInstance(config["callbacks"][0], AgentLatencyProfiler)
        self.assertEqual(config["recursion_limit"], 20)
        self.assertEqual(record["duration_ms"], 2000)
        self.assertEqual(record["latency_profile"]["serialization_ms"], 125)
        self.assertEqual(record["latency_profile"]["evaluation_ms"], 250)
        self.assertIsNone(record["latency_profile"]["orchestration_ms"])
