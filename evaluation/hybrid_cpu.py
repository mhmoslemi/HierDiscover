"""Dispatch one logical evaluation across local CPUs and Nibi."""

from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
import threading


@dataclass
class _Evaluation:
    function: object
    args: tuple
    kwargs: dict
    future: Future = field(default_factory=Future)
    started: bool = False
    local_timeout: bool = False


class HybridCpuPool:
    """Keep both sites busy without holding a local worker during remote retry."""

    def __init__(self, local_pool, remote_pool, *, local_workers, remote_workers,
                 rollout_count, remote_tail=30, retry_local_timeouts=True):
        self._pools = {"local": local_pool, "nibi": remote_pool}
        self._free = {"local": local_workers, "nibi": remote_workers}
        self._condition = threading.Condition()
        self._regular = deque()
        self._remote_only = deque()
        self._outstanding = set()
        self._submitted = 0
        self._total = rollout_count
        self._tail_start = max(0, rollout_count - remote_tail)
        self._retry_local_timeouts = retry_local_timeouts
        self._closing = False
        self._pumping = False

    def _next_index(self):
        if self._closing:
            raise RuntimeError("Evaluation pool is shutting down")
        if self._submitted >= self._total:
            raise RuntimeError("More evaluations submitted than this step's rollout count")
        index = self._submitted
        self._submitted += 1
        return index

    def skip(self):
        """Malformed rollout positions still count toward the end of the batch."""
        with self._condition:
            self._next_index()

    def submit(self, function, /, *args, **kwargs):
        item = _Evaluation(function, args, kwargs)
        with self._condition:
            index = self._next_index()
            self._outstanding.add(item.future)
            queue = self._remote_only if index >= self._tail_start else self._regular
            queue.append(item)
        self._pump()
        return item.future

    def _pump(self):
        with self._condition:
            if self._pumping:
                return
            self._pumping = True
        while True:
            actions = []
            with self._condition:
                for site in ("local", "nibi"):
                    while self._free[site]:
                        queue = (self._remote_only if site == "nibi" and self._remote_only
                                 else self._regular)
                        if not queue:
                            break
                        item = queue.popleft()
                        if not item.started:
                            if not item.future.set_running_or_notify_cancel():
                                self._outstanding.discard(item.future)
                                self._condition.notify_all()
                                continue
                            item.started = True
                        self._free[site] -= 1
                        actions.append((site, item))
                if not actions:
                    self._pumping = False
                    return
            # Completion callbacks may run inline. Keep them outside our lock,
            # and let this loop drain ready work instead of recursively pumping.
            for site, item in actions:
                try:
                    future = self._pools[site].submit(
                        item.function, *item.args, **item.kwargs, evaluation_site=site)
                except Exception as error:
                    future = Future()
                    future.set_exception(error)
                future.add_done_callback(
                    lambda completed, site=site, item=item: self._finished(site, item, completed))

    def _finished(self, site, item, future):
        result, error = None, None
        try:
            result = future.result()
        except BaseException as failure:
            error = failure
        retry = (self._retry_local_timeouts and error is None and site == "local"
                 and not getattr(result, "valid", False)
                 and getattr(result, "failure_kind", "") == "timeout")
        with self._condition:
            self._free[site] += 1
            if retry:
                item.local_timeout = True
                self._remote_only.appendleft(item)
        if retry:
            self._pump()
            return
        try:
            if error is not None:
                item.future.set_exception(error)
            else:
                result.evaluation_site = site
                result.local_timeout_retry = item.local_timeout
                item.future.set_result(result)
        finally:
            with self._condition:
                self._outstanding.discard(item.future)
                self._condition.notify_all()
                finished = self._closing and not self._outstanding
            self._pump()
            if finished:
                for pool in self._pools.values():
                    pool.shutdown(wait=False)

    def shutdown(self, wait=True, *, cancel_futures=False):
        pending = []
        with self._condition:
            self._closing = True
            if cancel_futures:
                pending = list(self._regular) + list(self._remote_only)
                self._regular.clear()
                self._remote_only.clear()
                for item in pending:
                    self._outstanding.discard(item.future)
                self._condition.notify_all()
        for item in pending:
            if item.started:
                item.future.set_exception(RuntimeError("Pending Nibi retry was cancelled"))
            else:
                item.future.cancel()
        with self._condition:
            if wait:
                self._condition.wait_for(lambda: not self._outstanding)
            finished = not self._outstanding
        if finished:
            for pool in self._pools.values():
                pool.shutdown(wait=wait, cancel_futures=cancel_futures)
