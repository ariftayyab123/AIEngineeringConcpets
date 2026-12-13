from threading import Event
import unittest
from unittest.mock import patch

from . import worker_lifecycle as worker


class RetrievalWorkerLifecycleTests(unittest.TestCase):
    def setUp(self):
        ready = patch.object(worker, "_ready", Event())
        model = patch.object(worker, "_embedding_model")
        collection = patch.object(worker, "open_invoice_collection")
        for patcher in (ready, model, collection):
            self.addCleanup(patcher.stop)
        ready.start()
        self.model = model.start()
        self.collection = collection.start()
        self.model.return_value.embed_query.return_value = [0.1] * 384
        self.collection.return_value.count.return_value = 1

    def test_alive_before_initialization_is_not_ready(self):
        self.assertEqual(worker.get_retrieval_readiness(), {"ready": False})
        self.model.assert_not_called()
        self.collection.assert_not_called()

    def test_success_validates_dependencies_and_marks_ready(self):
        worker.initialize_retrieval_worker()
        self.assertEqual(worker.get_retrieval_readiness(), {"ready": True})
        self.model.return_value.embed_query.assert_called_once()
        self.collection.return_value.count.assert_called_once_with()

    def test_invalid_dimension_or_nonfinite_probe_keeps_worker_unready(self):
        for vector in ([0.1] * 383, [float("nan")] * 384, [float("inf")] * 384):
            with self.subTest(length=len(vector), first=vector[0]):
                self.model.return_value.embed_query.return_value = vector
                with self.assertRaisesRegex(ValueError, "384 finite"):
                    worker.initialize_retrieval_worker()
                self.assertEqual(worker.get_retrieval_readiness(), {"ready": False})
        self.collection.assert_not_called()

    def test_model_initialization_failure_keeps_worker_unready(self):
        self.model.side_effect = RuntimeError("model load failed")
        with self.assertRaisesRegex(RuntimeError, "model load failed"):
            worker.initialize_retrieval_worker()
        self.assertEqual(worker.get_retrieval_readiness(), {"ready": False})
        self.collection.assert_not_called()

    def test_chroma_open_and_access_failures_allow_a_later_retry(self):
        self.collection.side_effect = OSError("cannot open collection")
        with self.assertRaisesRegex(OSError, "cannot open"):
            worker.initialize_retrieval_worker()
        self.assertEqual(worker.get_retrieval_readiness(), {"ready": False})

        self.collection.side_effect = None
        self.collection.return_value.count.side_effect = OSError("cannot read collection")
        with self.assertRaisesRegex(OSError, "cannot read"):
            worker.initialize_retrieval_worker()
        self.assertEqual(worker.get_retrieval_readiness(), {"ready": False})

        self.collection.return_value.count.side_effect = None
        worker.initialize_retrieval_worker()
        self.assertEqual(worker.get_retrieval_readiness(), {"ready": True})

    def test_empty_collection_is_unready_under_benchmark_contract(self):
        self.collection.return_value.count.return_value = 0
        with self.assertRaisesRegex(RuntimeError, "nonempty"):
            worker.initialize_retrieval_worker()
        self.assertEqual(worker.get_retrieval_readiness(), {"ready": False})

    def test_repeated_initialization_reuses_successful_startup(self):
        worker.initialize_retrieval_worker()
        worker.initialize_retrieval_worker()
        self.model.assert_called_once_with()
        self.model.return_value.embed_query.assert_called_once()
        self.collection.assert_called_once_with()
