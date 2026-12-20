"""Instrument one evaluation at a time, with a separate bounded retry coordinator."""

from math import isfinite
import os
from time import perf_counter, sleep

import httpx
from langchain_core.messages import HumanMessage
from langchain_core.runnables import Runnable
from langchain_core.runnables import RunnableConfig
from langchain_core.utils.uuid import uuid7

from agent.invoice_agent import build_invoice_agent

from .agent_tool_evaluators import evaluate_agent_tool_case
from .agent_latency_profiler import AgentLatencyProfiler
from .repeatability_experiment import AttemptRecord, Outcome
from .test_cases import AGENT_TOOL_CASES


# Classify the actual exception and its causal chain. Connection errors and
# selected timeouts are transient transport failures; other exceptions must
# remain distinct so implementation or evaluator defects are visible. Preserve
# the original exception class in the report.
def classify_runtime_failure(error: Exception) -> tuple[Outcome, bool]:
    """Keep transport classification separate from the narrower retry allowlist."""
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout, ConnectionRefusedError)):
            return "transport_error", True
        if isinstance(current, httpx.RequestError):
            return "transport_error", False
        current = current.__cause__ or current.__context__
    return "execution_error", False


# Purpose: Resolve the case, model and agent.
# Why: Complete setup before timing begins.
# Input: test_id (str), agent (Runnable | None), model (str | None), case (dict | None)
# Output: Agent, model identity and case.
# Design: Require a valid case and model name.
def _prepare_execution(
    test_id: str, agent: Runnable | None, model: str | None, case: dict | None,
) -> tuple[Runnable, str, dict]:
    if case is None:
        case = next((item for item in AGENT_TOOL_CASES if item["id"] == test_id), None)
    if case is None or case.get("id") != test_id or not isinstance(case.get("question"), str) or not case["question"].strip():
        raise ValueError("test_id must identify an evaluation case with a nonempty question.")
    if agent is None:
        agent = build_invoice_agent()
    model = model if model is not None else os.environ.get("LLM_MODEL")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must contain the configured model identity.")
    return agent, model, case


# Purpose: Validate request and attempt identifiers.
# Why: Keep diagnostic records linked to the correct request.
# Input: request_id (str), test_id (str), number (int)
# Output: No value; raises if invalid.
# Design: Require nonempty IDs and positive integer attempt number.
def _validate_identity(request_id: str, test_id: str, number: int) -> None:
    if any(not isinstance(value, str) or not value.strip() for value in (request_id, test_id)):
        raise ValueError("request_id and test_id must contain text.")
    if type(number) is not int or number < 1:
        raise ValueError("attempt_number must be a positive integer.")


# Purpose: Sum complete provider timing values.
# Why: Compare provider duration with wall-clock duration.
# Input: messages (list[dict])
# Output: Milliseconds or None.
# Design: Convert Ollama nanoseconds to milliseconds; preserve unknown times.
def _model_duration_ms(messages: list[dict]) -> float | None:
    """Sum complete Ollama call timings, converting its nanoseconds to milliseconds.

    Original provider metadata remains in messages. Partial or unavailable model
    timings stay unknown; neither they nor zero replace measured wall-clock time.
    """
    metadata = [message.get("response_metadata", {}) for message in messages if message.get("type") == "ai"]
    durations = [item.get("total_duration") for item in metadata]
    if not metadata or not all(item.get("model_provider") == "ollama" for item in metadata):
        return None
    if not all(type(value) in (int, float) and isfinite(value) and value >= 0 for value in durations):
        return None
    return sum(durations) / 1_000_000


# An attempt corresponds to one agent invocation. Prepare dependencies outside
# the timed boundary, allocate a unique run identifier, and attach request,
# attempt and case metadata to RunnableConfig for LangSmith correlation.
# Measure elapsed wall time using perf_counter and preserve it even if
# execution or evaluation raises. Evaluate the returned message history with
# the existing checks; classify transport, execution and quality failures
# separately.
def execute_instrumented_attempt(
    request_id: str, test_id: str, attempt_number: int, *,
    agent: Runnable | None = None, model: str | None = None,
    case: dict | None = None, round_number: int = 1,
    profile: bool = False,
) -> AttemptRecord:
    """Execute exactly one agent evaluation and record its outcome.

    Timing includes invoke, existing quality checks and trace serialization. Agent
    initialization and input preparation happen before timing. Setup validation
    errors propagate before an attempt begins. This function never retries.
    """
    _validate_identity(request_id, test_id, attempt_number)
    if type(round_number) is not int or round_number < 1:
        raise ValueError("round_number must be a positive integer.")
    agent, model, case = _prepare_execution(test_id, agent, model, case)
    inputs = {"messages": [HumanMessage(content=case["question"])]}
    attempt: AttemptRecord = {
        "request_id": request_id, "attempt_id": f"{request_id}:a{attempt_number}",
        "round": round_number, "test_id": test_id, "attempt_number": attempt_number,
        "outcome": "execution_error", "error_type": None, "error_module": None,
        "error_message": None, "model": model, "duration_ms": None,
        "model_duration_ms": None, "is_retry": attempt_number > 1,
        "retry_of": f"{request_id}:a{attempt_number - 1}" if attempt_number > 1 else None,
        "source_report": None, "source_record_index": None, "checks": {},
        "is_transient": False, "messages": [],
    }
    profiler = AgentLatencyProfiler(model) if profile else None
    run_id = uuid7()
    attempt["trace_id"] = str(run_id)
    config: RunnableConfig = {
        "recursion_limit": 20,
        "run_id": run_id,
        "run_name": "invoice-agent evaluation",
        "tags": ["invoice-evaluation"],
        "metadata": {
            "request_id": request_id,
            "attempt_id": attempt["attempt_id"],
            "test_id": test_id,
        },
    }
    if profiler is not None:
        config["callbacks"] = [profiler]
    serialization_ms = evaluation_ms = None
    stage = "execution"
    started = perf_counter()
    try:
        result = agent.invoke(inputs, config=config)
        stage = "evaluation"
        messages = result["messages"]
        serialization_started = perf_counter() if profile else None
        try:
            attempt["messages"] = [message.model_dump(mode="json") for message in messages]
        finally:
            if serialization_started is not None:
                serialization_ms = (perf_counter() - serialization_started) * 1000
        attempt["model_duration_ms"] = _model_duration_ms(attempt["messages"])
        evaluation_started = perf_counter() if profile else None
        try:
            checks = evaluate_agent_tool_case(messages, case)
        finally:
            if evaluation_started is not None:
                evaluation_ms = (perf_counter() - evaluation_started) * 1000
        if not checks:
            raise ValueError("The evaluator returned no checks.")
        if not isinstance(checks, dict):
            raise ValueError("The evaluator must return a dictionary of checks.")
        # Validate every flag before all() can short-circuit or accept truthy strings.
        for name, check in checks.items():
            if not isinstance(check, dict) or type(check.get("passed")) is not bool:
                raise ValueError(f"Evaluator check {name!r} must contain a Boolean 'passed' value.")
        attempt["checks"] = checks
        attempt["outcome"] = "passed" if all(check["passed"] for check in checks.values()) else "evaluation_failed"
    except Exception as error:
        # Evaluator exceptions are execution errors, even if their cause is HTTP.
        outcome, transient = classify_runtime_failure(error) if stage == "execution" else ("execution_error", False)
        attempt.update({
            "outcome": outcome, "is_transient": transient,
            "error_type": type(error).__name__, "error_module": type(error).__module__,
            "error_message": str(error),
            "checks": {"runtime": {"passed": False, "reason": f"{type(error).__name__}: {error}"}},
        })
    finally:
        attempt["duration_ms"] = (perf_counter() - started) * 1000
    if profiler is not None:
        attempt["latency_profile"] = {
            "events": profiler.events,
            "serialization_ms": serialization_ms,
            "evaluation_ms": evaluation_ms,
            "largest_callback_span": max(profiler.events, key=lambda event: event["duration_ms"], default=None),
            "orchestration_ms": None,
        }
    return attempt


# A logical request may include multiple individual attempts. Reuse the agent
# and invoke the single-attempt boundary until it succeeds or reaches the
# configured bound. Retry only recognized transient transport failures.
# Preserve every failed attempt so eventual success cannot hide first-attempt
# reliability.
def execute_request_with_retries(
    request_id: str, test_id: str, max_attempts: int = 2, *,
    agent: Runnable | None = None, model: str | None = None,
    case: dict | None = None, round_number: int = 1, retry_delay_seconds: float = 1.0,
    profile: bool = False,
) -> dict:
    """Execute one logical request, retaining all attempts and retrying transient transport failures.

    Each retry re-executes the whole agent. Current invoice tools only read evidence.
    max_attempts includes the first invocation. No quality failure is retried.
    """
    _validate_identity(request_id, test_id, 1)
    if type(max_attempts) is not int or not 1 <= max_attempts <= 5:
        raise ValueError("max_attempts must be an integer from 1 to 5.")
    if type(round_number) is not int or round_number < 1:
        raise ValueError("round_number must be a positive integer.")
    if type(retry_delay_seconds) not in (int, float) or not isfinite(retry_delay_seconds) or not 0 <= retry_delay_seconds <= 60:
        raise ValueError("retry_delay_seconds must be finite and between 0 and 60.")
    agent, model, case = _prepare_execution(test_id, agent, model, case)
    attempts: list[AttemptRecord] = []
    for number in range(1, max_attempts + 1):
        attempt = execute_instrumented_attempt(
            request_id, test_id, number, agent=agent, model=model, case=case, round_number=round_number,
            profile=profile,
        )
        attempts.append(attempt)
        if attempt["outcome"] != "transport_error" or not attempt["is_transient"] or number == max_attempts:
            break
        sleep(retry_delay_seconds)
    final = attempts[-1]
    return {
        "request_id": request_id, "test": case, "outcome": final["outcome"],
        "checks": final["checks"], "passed": final["outcome"] == "passed",
        "messages": final["messages"], "attempts": attempts,
    }
