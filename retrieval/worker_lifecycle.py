"""Startup readiness for one retrieval worker process."""

from math import isfinite
from threading import Event, Lock

from langsmith import tracing_context

from retrieval.semantic_search import VECTOR_DIMENSIONS, _embedding_model
from vectorstore.chroma_experiment import open_invoice_collection


_ready = Event()
_initialization_lock = Lock()


def initialize_retrieval_worker() -> None:
    """Initialize and validate retrieval dependencies for the benchmark worker."""
    with _initialization_lock:
        if _ready.is_set():
            return

        with tracing_context(enabled=False):
            vector = _embedding_model().embed_query("Retrieval worker readiness probe")
        if len(vector) != VECTOR_DIMENSIONS or not all(map(isfinite, vector)):
            raise ValueError(f"Readiness probe must return {VECTOR_DIMENSIONS} finite values.")

        collection = open_invoice_collection()
        if collection.count() == 0:
            raise RuntimeError("The benchmark requires a nonempty invoice collection.")
        _ready.set()


def get_retrieval_readiness() -> dict[str, bool]:
    """Return startup readiness without querying dependencies."""
    return {"ready": _ready.is_set()}
