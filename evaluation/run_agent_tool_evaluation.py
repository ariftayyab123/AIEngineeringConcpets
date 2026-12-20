"""Run A01-A06 against the same two-tool invoice agent and capture actual traces."""

import argparse
import json
import os
from pathlib import Path

from langchain_core.runnables import Runnable

from agent.invoice_agent import build_invoice_agent

from .live_attempt_runner import execute_request_with_retries
from .repeatability_experiment import summarize_attempts
from .test_cases import AGENT_TOOL_CASES


# Purpose: Run an evaluation case through the shared coordinator.
# Why: Reuse the retry logic from the CLI.
# Input: agent (Runnable), case (dict), model (str), round_number (int), max_attempts (int), retry_delay_seconds (float), profile (bool)
# Output: Logical request result.
# Design: Construct the request ID from the round and case identifier.
def run_case_attempts(
    agent: Runnable, case: dict, *, model: str, round_number: int = 1,
    max_attempts: int = 2, retry_delay_seconds: float = 1.0,
    profile: bool = False,
) -> dict:
    """Keep the existing CLI entry point while delegating attempt coordination."""
    return execute_request_with_retries(
        f"r{round_number}:{case['id']}", case["id"], max_attempts,
        agent=agent, model=model, case=case, round_number=round_number,
        retry_delay_seconds=retry_delay_seconds,
        profile=profile,
    )


# Purpose: Run agent tool evaluation cases.
# Why: Allow the run agent tool evaluation workflow to run independently.
# Input: Command-line options or module defaults.
# Output: Console output and any requested diagnostic files.
# Design: Use the module workflow and report its result.
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the existing two-tool invoice agent.")
    parser.add_argument("--test", choices=["all", *[case["id"] for case in AGENT_TOOL_CASES]], default="all")
    parser.add_argument("--debug", action="store_true", help="Print tool calls, results and final answers.")
    parser.add_argument("--output", type=Path, help="Save the checks and actual message histories as JSON.")
    parser.add_argument("--max-attempts", type=int, choices=range(1, 6), default=2, help="Total agent invocations per case, including the first (default: 2).")
    parser.add_argument("--round", type=int, default=1, help="Positive round number used to identify logical requests.")
    parser.add_argument("--profile", action="store_true", help="Capture model, tool and evaluation timings.")
    args = parser.parse_args()
    if args.round < 1:
        parser.error("--round must be positive.")
    if args.output and args.output.exists():
        parser.error("Use a new output path; existing diagnostic reports are preserved.")
    cases = [case for case in AGENT_TOOL_CASES if args.test in ("all", case["id"])]
    agent = build_invoice_agent()
    model = os.environ["LLM_MODEL"]
    reports: list[dict] = []
    for case in cases:
        print(f"\nTest ID: {case['id']}\nQuestion: {case['question']}", flush=True)
        report = run_case_attempts(agent, case, model=model, round_number=args.round, max_attempts=args.max_attempts, profile=args.profile)
        reports.append(report)
        for attempt in report["attempts"]:
            print(f"Attempt {attempt['attempt_number']} | Retry: {attempt['is_retry']} | {attempt['outcome']} | {attempt['duration_ms']:.2f} ms", flush=True)
            if attempt["error_type"]:
                print(f"{attempt['error_type']}: {attempt['error_message']}", flush=True)
            if args.debug:
                for message in attempt["messages"]:
                    if message["type"] == "ai" and message.get("tool_calls"):
                        print(f"AIMessage.tool_calls: {message['tool_calls']}", flush=True)
                    elif message["type"] == "tool":
                        print(f"ToolMessage ID: {message['tool_call_id']} | Status: {message.get('status')}\n{message['content']}", flush=True)
                if attempt["messages"]:
                    print(f"Final answer:\n{attempt['messages'][-1]['content']}", flush=True)
        for name, check in report["checks"].items():
            print(f"{name}: {'PASS' if check['passed'] else 'FAIL'} | {check['reason']}", flush=True)
        print(f"Overall: {'PASS' if report['passed'] else 'FAIL'}", flush=True)
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x" if len(reports) == 1 else "w", encoding="utf-8") as output:
                json.dump(reports, output, indent=2, ensure_ascii=False, allow_nan=False)
    print(f"\nSummary: {sum(report['passed'] for report in reports)}/{len(reports)} passed.", flush=True)
    attempts = [attempt for report in reports for attempt in report["attempts"]]
    print(f"Attempt summary: {json.dumps(summarize_attempts(attempts))}", flush=True)
    if not all(report["passed"] for report in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
