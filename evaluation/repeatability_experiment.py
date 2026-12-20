"""Aggregate immutable attempt records without invoking a model or opening Chroma."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re
from typing import Literal, NotRequired, TypedDict


# Legacy labels remain readable; new live records use the four canonical labels.
Outcome = Literal["passed", "evaluation_failed", "transport_error", "execution_error", "connect_timeout", "read_timeout", "runtime_error"]
OUTCOMES = ("passed", "evaluation_failed", "transport_error", "execution_error", "connect_timeout", "read_timeout", "runtime_error")
RUNTIME_OUTCOMES = ("transport_error", "execution_error", "connect_timeout", "read_timeout", "runtime_error")


class AttemptRecord(TypedDict):
    trace_id: NotRequired[str]
    latency_profile: NotRequired[dict]
    request_id: NotRequired[str]
    attempt_id: str
    round: int
    test_id: str
    attempt_number: int
    outcome: Outcome
    error_type: str | None
    error_message: str | None
    model: str
    duration_ms: float | None
    model_duration_ms: float | None
    is_retry: bool
    retry_of: str | None
    source_report: str | None
    source_record_index: int | None
    checks: dict
    error_module: NotRequired[str | None]
    is_transient: NotRequired[bool]
    messages: NotRequired[list[dict]]


# Purpose: Get the logical request ID from an attempt.
# Why: Associate retries with the same request.
# Input: attempt (AttemptRecord)
# Output: Request identifier string.
# Design: Use the explicit ID or legacy round and test ID.
def _request_key(attempt: AttemptRecord) -> str:
    return attempt.get("request_id", f"r{attempt['round']}:{attempt['test_id']}")


# Purpose: Validate attempts and their retry relationships.
# Why: Prevent malformed histories from distorting metrics.
# Input: attempts (list[AttemptRecord])
# Output: No return value; raises on invalid data.
# Design: Check outcomes, identifiers, durations, and retry links.
def _validate_attempts(attempts: list[AttemptRecord]) -> None:
    if not isinstance(attempts, list):
        raise ValueError("attempts must be a list.")
    groups: dict[str, list[AttemptRecord]] = defaultdict(list)
    seen: set[str] = set()
    for attempt in attempts:
        if not isinstance(attempt, dict):
            raise ValueError("Every attempt must be a record.")
        for key in ("round", "attempt_number"):
            if type(attempt.get(key)) is not int or attempt[key] < 1:
                raise ValueError(f"{key} must be a positive integer.")
        for key in ("test_id", "model", "attempt_id"):
            if not isinstance(attempt.get(key), str) or not attempt[key].strip():
                raise ValueError(f"{key} must contain text.")
        if "request_id" in attempt:
            if not isinstance(attempt["request_id"], str) or not attempt["request_id"].strip():
                raise ValueError("request_id must contain text.")
            if attempt["attempt_id"] != f"{attempt['request_id']}:a{attempt['attempt_number']}":
                raise ValueError("Attempt ID must identify its request and attempt number.")
        if attempt.get("outcome") not in OUTCOMES:
            raise ValueError("Unknown outcome label.")
        if attempt["attempt_id"] in seen:
            raise ValueError("An attempt must be counted once: duplicate attempt ID.")
        seen.add(attempt["attempt_id"])
        for key in ("duration_ms", "model_duration_ms"):
            value = attempt.get(key)
            if value is not None and (type(value) not in (int, float) or not isfinite(value) or value < 0):
                raise ValueError(f"{key} must be a finite nonnegative duration or None.")
        if type(attempt.get("is_retry")) is not bool:
            raise ValueError("is_retry must be a boolean.")
        if attempt["outcome"] in RUNTIME_OUTCOMES and (
            not isinstance(attempt.get("error_type"), str) or not attempt["error_type"].strip()
        ):
            raise ValueError("Runtime failures require an error_type.")
        if attempt["outcome"] == "passed" and (attempt.get("error_type") or attempt.get("error_message")):
            raise ValueError("A passed attempt cannot contain error details.")
        groups[_request_key(attempt)].append(attempt)
    for chain in groups.values():
        chain = sorted(chain, key=lambda attempt: attempt["attempt_number"])
        for index, attempt in enumerate(chain):
            previous = chain[index - 1] if index else None
            if attempt["attempt_number"] != index + 1:
                raise ValueError("Attempt numbers must be consecutive within a logical request.")
            if attempt["is_retry"] != bool(previous) or attempt.get("retry_of") != (previous["attempt_id"] if previous else None):
                raise ValueError("Retry relationships must reference the preceding attempt.")
            if previous and (
                (previous["model"], previous["round"], previous["test_id"]) != (attempt["model"], attempt["round"], attempt["test_id"])
                or previous["outcome"] == "passed"
            ):
                raise ValueError("A retry must keep its model and follow an unsuccessful attempt.")


# Purpose: Count the outcomes of recorded attempts.
# Why: Provide consistent denominators for reliability metrics.
# Input: attempts (list[AttemptRecord])
# Output: Counter of outcomes.
# Design: Count each attempt once.
def _counts(attempts: list[AttemptRecord]) -> Counter:
    _validate_attempts(attempts)
    return Counter(attempt["outcome"] for attempt in attempts)


# Purpose: Calculate the fraction of attempts that completed evaluation.
# Why: Measure transport reliability independently of answer quality.
# Input: attempts (list[AttemptRecord])
# Output: Fraction or None for no attempts.
# Design: Count passed and evaluation-failed attempts as completed.
def calculate_transport_reliability(attempts: list[AttemptRecord]) -> float | None:
    """Completed evaluations / all attempts; None when there are no attempts."""
    counts = _counts(attempts)
    return (counts["passed"] + counts["evaluation_failed"]) / len(attempts) if attempts else None


# Purpose: Calculate the fraction of completed evaluations that passed.
# Why: Measure quality when evaluation completes.
# Input: attempts (list[AttemptRecord])
# Output: Fraction or None when no evaluation completed.
# Design: Use completed evaluations as the denominator.
def calculate_conditional_success(attempts: list[AttemptRecord]) -> float | None:
    """Passed / completed evaluations; None when no evaluation completed."""
    counts = _counts(attempts)
    completed = counts["passed"] + counts["evaluation_failed"]
    return counts["passed"] / completed if completed else None


# Purpose: Calculate the fraction of all attempts that passed.
# Why: Measure success including failed calls.
# Input: attempts (list[AttemptRecord])
# Output: Fraction or None for no attempts.
# Design: Include all attempts in the denominator.
def calculate_end_to_end_success(attempts: list[AttemptRecord]) -> float | None:
    """Passed / all attempts, including transport errors in the denominator."""
    counts = _counts(attempts)
    return counts["passed"] / len(attempts) if attempts else None


# Purpose: Calculate success per logical request.
# Why: Avoid counting retries as new user requests.
# Input: attempts (list[AttemptRecord]), first_attempt_only (bool)
# Output: Fraction or None for no requests.
# Design: Group by request identity and optionally use only the first attempt.
def calculate_request_success(attempts: list[AttemptRecord], *, first_attempt_only: bool = False) -> float | None:
    """Success per explicit request ID, falling back to legacy round and test ID."""
    _validate_attempts(attempts)
    requests: dict[str, AttemptRecord] = {}
    for attempt in sorted(attempts, key=lambda item: item["attempt_number"]):
        key = _request_key(attempt)
        if not first_attempt_only or key not in requests:
            requests[key] = attempt
    return sum(attempt["outcome"] == "passed" for attempt in requests.values()) / len(requests) if requests else None


# Purpose: Summarize attempt and request outcomes.
# Why: Report reliability and quality with consistent denominators.
# Input: attempts (list[AttemptRecord])
# Output: Summary dictionary.
# Design: Preserve separate request and attempt counts.
def summarize_attempts(attempts: list[AttemptRecord]) -> dict:
    """Use the same attempt and logical-request denominators for saved and live runs."""
    counts = _counts(attempts)
    request_count = len({_request_key(attempt) for attempt in attempts})
    return {
        "attempt_count": len(attempts), "logical_request_count": request_count,
        "outcome_counts": {outcome: counts[outcome] for outcome in OUTCOMES},
        "metrics": {
            "transport_reliability": calculate_transport_reliability(attempts),
            "conditional_success": calculate_conditional_success(attempts),
            "end_to_end_attempt_success": calculate_end_to_end_success(attempts),
            "first_attempt_request_success": calculate_request_success(attempts, first_attempt_only=True),
            "final_request_success_after_retry": calculate_request_success(attempts),
        },
        "denominators": {"transport_reliability": len(attempts), "conditional_success": counts["passed"] + counts["evaluation_failed"], "end_to_end_attempt_success": len(attempts), "request_success": request_count},
        "retry_count": sum(attempt["is_retry"] for attempt in attempts),
    }


# Purpose: Read saved reports and archived connection errors.
# Why: Reconstruct historical execution and retry order.
# Input: directory (Path), model (str)
# Output: Attempts, files and provenance.
# Design: Use the documented archive order and reject inconsistent histories.
def import_saved_attempts(directory: Path, model: str) -> tuple[list[AttemptRecord], dict[str, str], dict]:
    """Import archived pre-response connection errors before each final case result.

    This ordering follows the documented archive/resume protocol, not file mtimes.
    Other runtime errors are rejected rather than guessed to be transport errors.
    """
    attempts: list[AttemptRecord] = []
    files: dict[str, str] = {}
    model_digests: set[str] = set()
    document_hashes: set[str] = set()
    for round_number in (1, 2, 3):
        previous: dict[str, AttemptRecord] = {}
        error_path = directory / f"round_{round_number}_transport_errors.json"
        paths = ([error_path] if error_path.exists() else []) + [directory / f"round_{round_number}.json"]
        for path in paths:
            data = path.read_bytes()
            files[path.name] = sha256(data).hexdigest()
            reports = json.loads(data)
            if not isinstance(reports, list):
                raise ValueError(f"Expected a report list in {path}.")
            for record_index, report in enumerate(reports):
                test_id = report["test"]["id"]
                if "attempts" in report:
                    # Live reports already retain the complete retry chain. Never
                    # reduce them to the final result or invent missing durations.
                    embedded = report["attempts"]
                    _validate_attempts(embedded)
                    if not embedded or path == error_path or test_id in previous:
                        raise ValueError("Embedded attempts cannot be empty or mixed with archived retries.")
                    for saved in sorted(embedded, key=lambda item: item["attempt_number"]):
                        if (saved["round"], saved["test_id"], saved["model"]) != (round_number, test_id, model):
                            raise ValueError("Embedded attempt identity does not match its report.")
                        attempt = {**saved, "source_report": path.name, "source_record_index": record_index}
                        attempts.append(attempt)
                    previous[test_id] = attempts[-1]
                    continue
                runtime = report["checks"].get("runtime")
                error_type, error_message = None, None
                if runtime:
                    reason = runtime["reason"]
                    if report["messages"] or not reason.startswith("ConnectError:"):
                        raise ValueError(f"Cannot classify runtime failure in {path}: {reason}")
                    outcome: Outcome = "transport_error"
                    error_type, error_message = reason.split(":", 1)
                    error_message = error_message.strip()
                else:
                    if path == error_path or type(report["passed"]) is not bool or not report["messages"]:
                        raise ValueError(f"Missing completed evaluation trace in {path}.")
                    outcome = "passed" if report["passed"] else "evaluation_failed"
                prior = previous.get(test_id)
                number = prior["attempt_number"] + 1 if prior else 1
                ai_metadata = [message.get("response_metadata", {}) for message in report["messages"] if message.get("type") == "ai"]
                for metadata in ai_metadata:
                    observed_model = metadata.get("model") or metadata.get("model_name")
                    if observed_model and observed_model != model:
                        raise ValueError(f"Unexpected model {observed_model} in {path}.")
                    digest = metadata.get("model_digest") or metadata.get("digest")
                    if digest:
                        model_digests.add(digest)
                durations = [metadata.get("total_duration") for metadata in ai_metadata]
                model_duration = sum(durations) / 1_000_000 if durations and all(type(value) in (int, float) and isfinite(value) and value >= 0 for value in durations) else None
                for message in report["messages"]:
                    content = message.get("content")
                    if isinstance(content, str) and message.get("type") == "tool":
                        document_hashes.update(re.findall(r'"document_sha256":\s*"([0-9a-f]{64})"', content))
                attempt: AttemptRecord = {
                    "attempt_id": f"r{round_number}:{test_id}:a{number}",
                    "round": round_number, "test_id": test_id, "attempt_number": number,
                    "outcome": outcome, "error_type": error_type, "error_message": error_message,
                    "model": model, "duration_ms": None, "model_duration_ms": model_duration,
                    "is_retry": prior is not None, "retry_of": prior["attempt_id"] if prior else None,
                    "source_report": path.name, "source_record_index": record_index,
                    "checks": report["checks"],
                }
                attempts.append(attempt)
                previous[test_id] = attempt
    _validate_attempts(attempts)
    for attempt in attempts:
        for message in attempt.get("messages", []):
            metadata = message.get("response_metadata", {})
            observed_model = metadata.get("model") or metadata.get("model_name")
            if observed_model and observed_model != model:
                raise ValueError(f"Unexpected model {observed_model} in recorded messages.")
            digest = metadata.get("model_digest") or metadata.get("digest")
            if digest:
                model_digests.add(digest)
            if message.get("type") == "tool" and isinstance(message.get("content"), str):
                document_hashes.update(re.findall(r'"document_sha256":\s*"([0-9a-f]{64})"', message["content"]))
    provenance = {"historically_recorded_model_digests": sorted(model_digests), "source_document_sha256": sorted(document_hashes)}
    return attempts, files, provenance


# Purpose: Build the repeatability report from stored attempts.
# Why: Provide reproducible historical reliability metrics.
# Input: directory (Path), model (str)
# Output: Report dictionary.
# Design: Include schema version, model identity and attempt provenance.
def build_report(directory: Path, model: str) -> dict:
    attempts, files, provenance = import_saved_attempts(directory, model)
    snapshot_path = directory / "initial_snapshot.json"
    snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
    files[snapshot_path.name] = sha256(snapshot_path.read_bytes()).hexdigest()
    return {
        "schema_version": 2, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": model, "case_ids": sorted({attempt["test_id"] for attempt in attempts}),
        "attempts": attempts, **summarize_attempts(attempts),
        "reproducibility": {
            **provenance, "initial_snapshot": snapshot, "input_report_sha256": files,
            "historical_evaluator_sha256": {
                name: digest for name, digest in snapshot.get("files", {}).items()
                if name.startswith("evaluation/")
            },
            "aggregation_source_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
            "generation_settings": None,
            "limitations": [
                "Legacy reports lack wall-clock timing; only instrumented attempt durations are preserved. Generation settings may be unavailable.",
                "model_duration_ms sums provider-reported model-call durations; it is not attempt wall-clock time.",
                "A missing historical model digest cannot be reconstructed from a model alias.",
                "Legacy retry ordering follows the transport archive/resume protocol; live reports contain explicit retry links.",
            ],
        },
    }


# Purpose: Build a repeatability report.
# Why: Allow the repeatability experiment workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output and any requested diagnostic files.
# Design: Use the module workflow and report its result.
def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Aggregate saved attempts without model calls.")
    parser.add_argument("--input-dir", type=Path, default=root / "data/diagnostics/qwen35_4b_consistency_20261212")
    parser.add_argument("--output", type=Path, default=root / "data/diagnostics/repeatability_attempt_report.json")
    parser.add_argument("--model", default="qwen3.5:4b")
    args = parser.parse_args()
    if args.output.exists() or args.output.resolve().is_relative_to(args.input_dir.resolve()):
        parser.error("Use a new output file outside the original diagnostics directory.")
    report = build_report(args.input_dir, args.model)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"Attempts: {report['attempt_count']} | Logical requests: {report['logical_request_count']}")
    print(f"Outcomes: {report['outcome_counts']}")
    for name, rate in report["metrics"].items():
        print(f"{name}: {rate:.2%}" if rate is not None else f"{name}: undefined")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
