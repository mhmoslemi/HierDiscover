"""Share AC1 evaluations across Vulcan and Nibi without using local sandboxes."""

from collections import deque
from contextlib import ExitStack, contextmanager
import threading

from evaluation.vulcan import VulcanEvaluationError, VulcanEvaluator


class RemoteCpuEvaluator:
    def __init__(self, cfg):
        self._clients = []
        self._condition = threading.Condition()
        self._closed = False
        self._thread = threading.local()
        try:
            self._clients.append(VulcanEvaluator(cfg))
            self._clients.append(VulcanEvaluator.for_nibi(cfg))
            self._available = deque(client for client in self._clients
                                    for _ in range(client.capacity))
            self.capacity = len(self._available)
            self.cluster_name = "Vulcan + Nibi"
            self.host = " + ".join(client.host for client in self._clients)
            self.job_ids = [job for client in self._clients for job in client.job_ids]
            self.nodes = "; ".join(f"{client.cluster_name}: {client.nodes}" for client in self._clients)
        except BaseException:
            self.close()
            raise

    @contextmanager
    def evaluation_slot(self):
        client = getattr(self._thread, "client", None)
        if client is not None:
            yield client
            return
        with self._condition:
            self._condition.wait_for(lambda: self._closed or self._available)
            if self._closed:
                raise VulcanEvaluationError("Vulcan + Nibi evaluator is closed")
            client = self._available.popleft()
        self._thread.client = client
        try:
            yield client
        finally:
            del self._thread.client
            with self._condition:
                self._available.append(client)
                self._condition.notify()

    def run_code(self, *args, **kwargs):
        with self.evaluation_slot() as client:
            return client.run_code(*args, **kwargs)

    def bind_run(self, run_dir):
        for client in self._clients:
            client.bind_run(run_dir)

    def notify_step_best(self, step, stats, previous):
        # A run improvement is one event, even though two clusters are active.
        self._clients[0].notify_step_best(step, stats, previous)

    def notify_error_on_exit(self, exception_type, error, traceback):
        try:
            return self._clients[0].notify_error_on_exit(exception_type, error, traceback)
        finally:
            self.close()

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed = True
            self._condition.notify_all()
        with ExitStack() as cleanup:
            for client in self._clients:
                cleanup.callback(client.close)
