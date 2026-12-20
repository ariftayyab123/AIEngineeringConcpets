"""Collect model and tool wall-clock spans for one agent invocation."""

from threading import Lock
from time import perf_counter
from typing import NamedTuple
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler


class _Start(NamedTuple):
    time: float
    parent_id: UUID | None
    component: str
    name: str


class AgentLatencyProfiler(BaseCallbackHandler):
    """Ignore unmatched completions and retain the first start for each run."""

    # Purpose: Initialize profiler state.
    # Why: Collect timing information during agent execution.
    # Input: model_name (str)
    # Output: No return value; initializes state.
    # Design: Keep active runs and timing events on the instance.
    def __init__(self, model_name: str = "unknown"):
        self.model_name = model_name
        self.events: list[dict] = []
        self._active: dict[UUID, _Start] = {}
        self._finished: set[UUID] = set()
        self._lock = Lock()

    # Purpose: Record start for an agent component.
    # Why: Measure model and tool latency and preserve outcomes.
    # Input: run_id, parent_run_id, component, name
    # Output: No return value; updates timing state.
    # Design: Associate timing with the callback run ID.
    def _start(self, run_id, parent_run_id, component, name):
        with self._lock:
            if run_id not in self._active and run_id not in self._finished:
                self._active[run_id] = _Start(perf_counter(), parent_run_id, component, name)

    # Purpose: Record finish for an agent component.
    # Why: Measure model and tool latency and preserve outcomes.
    # Input: run_id, outcome, error_type
    # Output: No return value; updates timing state.
    # Design: Associate timing with the callback run ID.
    def _finish(self, run_id, outcome, error_type=None):
        with self._lock:
            start = self._active.pop(run_id, None)
            if start is None:
                return
            self._finished.add(run_id)
            self.events.append({
                "run_id": str(run_id),
                "parent_run_id": str(start.parent_id) if start.parent_id is not None else None,
                "component": start.component,
                "name": start.name,
                "duration_ms": (perf_counter() - start.time) * 1000,
                "outcome": outcome,
                "error_type": error_type,
            })

    # Purpose: Record on chat model start for an agent component.
    # Why: Measure model and tool latency and preserve outcomes.
    # Input: serialized, messages, run_id, parent_run_id, metadata, **kwargs
    # Output: No return value; updates timing state.
    # Design: Associate timing with the callback run ID.
    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, metadata=None, **kwargs):
        name = (metadata or {}).get("ls_model_name") or self.model_name
        self._start(run_id, parent_run_id, "llm", name)

    # Purpose: Record on llm start for an agent component.
    # Why: Measure model and tool latency and preserve outcomes.
    # Input: serialized, prompts, **kwargs
    # Output: No return value; updates timing state.
    # Design: Associate timing with the callback run ID.
    def on_llm_start(self, serialized, prompts, **kwargs):
        self.on_chat_model_start(serialized, prompts, **kwargs)

    # Purpose: Record on llm end for an agent component.
    # Why: Measure model and tool latency and preserve outcomes.
    # Input: response, run_id, **kwargs
    # Output: No return value; updates timing state.
    # Design: Associate timing with the callback run ID.
    def on_llm_end(self, response, *, run_id, **kwargs):
        self._finish(run_id, "completed")

    # Purpose: Record on llm error for an agent component.
    # Why: Measure model and tool latency and preserve outcomes.
    # Input: error, run_id, **kwargs
    # Output: No return value; updates timing state.
    # Design: Associate timing with the callback run ID.
    def on_llm_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, "failed", type(error).__name__)

    # Purpose: Record on tool start for an agent component.
    # Why: Measure model and tool latency and preserve outcomes.
    # Input: serialized, input_str, run_id, parent_run_id, **kwargs
    # Output: No return value; updates timing state.
    # Design: Associate timing with the callback run ID.
    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, **kwargs):
        name = (serialized or {}).get("name") or kwargs.get("name") or "unknown"
        self._start(run_id, parent_run_id, "tool", name)

    # Purpose: Record on tool end for an agent component.
    # Why: Measure model and tool latency and preserve outcomes.
    # Input: output, run_id, **kwargs
    # Output: No return value; updates timing state.
    # Design: Associate timing with the callback run ID.
    def on_tool_end(self, output, *, run_id, **kwargs):
        failed = getattr(output, "status", None) == "error"
        self._finish(run_id, "failed" if failed else "completed")

    # Purpose: Record on tool error for an agent component.
    # Why: Measure model and tool latency and preserve outcomes.
    # Input: error, run_id, **kwargs
    # Output: No return value; updates timing state.
    # Design: Associate timing with the callback run ID.
    def on_tool_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, "failed", type(error).__name__)
