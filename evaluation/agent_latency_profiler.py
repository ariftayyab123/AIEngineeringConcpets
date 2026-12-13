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

    def __init__(self, model_name: str = "unknown"):
        self.model_name = model_name
        self.events: list[dict] = []
        self._active: dict[UUID, _Start] = {}
        self._finished: set[UUID] = set()
        self._lock = Lock()

    def _start(self, run_id, parent_run_id, component, name):
        with self._lock:
            if run_id not in self._active and run_id not in self._finished:
                self._active[run_id] = _Start(perf_counter(), parent_run_id, component, name)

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

    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, metadata=None, **kwargs):
        name = (metadata or {}).get("ls_model_name") or self.model_name
        self._start(run_id, parent_run_id, "llm", name)

    def on_llm_start(self, serialized, prompts, **kwargs):
        self.on_chat_model_start(serialized, prompts, **kwargs)

    def on_llm_end(self, response, *, run_id, **kwargs):
        self._finish(run_id, "completed")

    def on_llm_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, "failed", type(error).__name__)

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, **kwargs):
        name = (serialized or {}).get("name") or kwargs.get("name") or "unknown"
        self._start(run_id, parent_run_id, "tool", name)

    def on_tool_end(self, output, *, run_id, **kwargs):
        failed = getattr(output, "status", None) == "error"
        self._finish(run_id, "failed" if failed else "completed")

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, "failed", type(error).__name__)
