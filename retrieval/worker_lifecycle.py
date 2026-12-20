"""Startup readiness for one retrieval worker process."""

from math import isfinite
from threading import Event, Lock

from langsmith import tracing_context

from retrieval.semantic_search import VECTOR_DIMENSIONS, _embedding_model
from vectorstore.chroma_experiment import open_invoice_collection


_ready = Event()
_initialization_lock = Lock()


# A worker should only report ready once its dependencies are usable. Serialize
# initialization with a lock so repeated calls cannot race, reuse the cached
# embedding model, validate a 384-value probe, and check the sample collection
# has documents. Set the readiness event only after success. This measures
# startup readiness rather than continuous health.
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


# Read the process-local readiness event without running an embedding or
# database query. Before successful startup the worker can be alive while
# returning ready=False.
def get_retrieval_readiness() -> dict[str, bool]:
    """Return startup readiness without querying dependencies."""
    return {"ready": _ready.is_set()}
