"""Optional shared-evaluator client; imports no model or CUDA dependencies."""

from __future__ import annotations

from concurrent.futures import Future, wait as wait_futures
from dataclasses import asdict
import fcntl
import json
from pathlib import Path
import socket
import threading
import time
import uuid

from config_validation import AHC_PROBLEMS
from evaluation.shared_service import PROTOCOL, atomic_json, receive, send


# Only scientific execution settings belong in durable request identities.
# Launch paths, free-memory estimates and resume flags change after a restart.
EVALUATION_CONFIG_KEYS = (
    "problem", "problem_type", "fail_score", "eval_cpus", "budget_s",
    "sandbox_timeout_s", "ac1_ttt_rollouts", "context_short", "seed",
    "target", "num_seed_states", "verification_timeout_s", "eval_memory_mb",
)
WEIGHTED_CONFIG_KEYS = ("eval_python", "local_eval_workers")


def rpc(socket_path, request, *, timeout=30):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(timeout)
        connection.connect(str(socket_path))
        send(connection, request)
        response = receive(connection)
    if "error" in response:
        if response.get("retryable"):
            raise ConnectionError(response["error"])
        raise RuntimeError(response["error"])
    return response["ok"]


def service_status(socket_path):
    result = rpc(socket_path, {"action": "health"}, timeout=5)
    if result.get("protocol") != PROTOCOL:
        raise RuntimeError("Incompatible shared evaluator protocol")
    if result.get("failure"):
        # The suite restarts failed brokers with the same durable queue.
        # A reported dispatch failure needs the same reconnect window as EOF.
        raise ConnectionError(result["failure"])
    return result


def _controller_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    handle = (directory / "controller.lock").open("a")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError("Another controller owns this run's shared evaluations; stop it before resuming") from None
    return handle


def reset_shared_attempt(run_dir, socket_path=None):
    """Cancel an old attempt before regenerating its unfinished training step."""
    directory = Path(run_dir) / "shared_eval"
    with _controller_lock(directory):
        path = directory / "identity.json"
        previous = json.loads(path.read_text()) if path.exists() else {}
        endpoint = previous.get("socket") or (str(socket_path) if socket_path else None)
        if previous.get("namespace") and endpoint:
            try:
                rpc(endpoint, {"action": "cancel", "namespace": previous["namespace"]})
            except OSError as error:
                # A stopped service cannot be a prerequisite for standalone use.
                print(f"[shared-eval] old service unavailable while retiring the attempt: {error}", flush=True)
        identity = {"protocol": PROTOCOL, "namespace": uuid.uuid4().hex,
                    "socket": str(socket_path) if socket_path else endpoint}
        atomic_json(path, identity)
    return identity["namespace"]


class SharedEvaluator:
    def __init__(self, cfg, run_dir):
        self.socket_path = str(Path(cfg.shared_eval_socket).expanduser().resolve())
        health = service_status(self.socket_path)
        self.health = health
        self.mode = health.get("mode", "pairs")
        self.capacity = int(health["workers"])
        self.cpu_count = int(health["cpu_count"])
        if self.mode == "weighted":
            if cfg.problem not in health["candidate_capacity"]:
                raise ValueError(f"The shared CPU budget does not include {cfg.problem}")
            self.capacity = int(health["candidate_capacity"][cfg.problem])
        else:
            # Workers own two CPUs, or one. AHC needs the whole pair; other tasks
            # may run a one-CPU candidate on either kind of worker.
            worker_cpus, extra = divmod(self.cpu_count, self.capacity)
            eval_cpus = getattr(cfg, "eval_cpus", None)
            if extra or worker_cpus not in (1, 2) or eval_cpus not in (
                    (2,) if cfg.problem in AHC_PROBLEMS else (1, 2)) or eval_cpus > worker_cpus:
                raise ValueError("Shared service and client must both use two CPUs per worker "
                                 "(or one CPU for a one-CPU candidate)")
        self.directory = Path(run_dir) / "shared_eval"
        self.lock_file = _controller_lock(self.directory)
        try:
            path = self.directory / "identity.json"
            identity = json.loads(path.read_text()) if path.exists() else {
                "protocol": PROTOCOL, "namespace": uuid.uuid4().hex}
            if identity.get("protocol") != PROTOCOL:
                raise RuntimeError("Incompatible saved shared-evaluation identity")
            identity["socket"] = self.socket_path
            atomic_json(path, identity)
            self.namespace = identity["namespace"]
            # A pair worker starts the AHC driver itself and needs its interpreter.
            keys = EVALUATION_CONFIG_KEYS + (
                WEIGHTED_CONFIG_KEYS if self.mode == "weighted"
                else ("eval_python",) if cfg.problem in AHC_PROBLEMS else ())
            self.config = {key: getattr(cfg, key) for key in keys if hasattr(cfg, key)}
            self.pending = {}
            self.states = {}
            self.completing = set()
            self.condition = threading.Condition(threading.RLock())
            self.closed = False
            self.error = None
            self.interval = float(getattr(cfg, "eval_progress_interval_s", 120))
            self.last_report = time.monotonic()
            self.thread = threading.Thread(target=self._poll, name="shared-eval-results", daemon=True)
            self.thread.start()
        except BaseException:
            self.lock_file.close()
            raise

    def submit(self, identity, text, parent, final_answer_text=None):
        payload = {"config": self.config, "text": text, "parent": asdict(parent),
                   "final_answer": final_answer_text}
        # Submit synchronously to the global broker: there is no per-run work
        # queue hiding earlier arrivals behind this client's worker limit.
        with self.condition:
            if self.closed:
                raise RuntimeError("Shared evaluator client is closed")
            if self.error is not None:
                raise self.error
            deadline = time.monotonic() + 120
            while True:
                try:
                    response = rpc(self.socket_path, {"action": "submit", "namespace": self.namespace,
                                                      "identity": identity, "payload": payload})
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    # A lost acknowledgment is safe: the broker deduplicates
                    # the exact request, including after service recovery.
                    self.condition.wait(timeout=0.5)
                    if self.closed:
                        raise RuntimeError("Shared evaluator client closed while submitting")
                    if self.error is not None:
                        raise self.error
            if identity in self.pending:
                return self.pending[identity]
            future = Future()
            self.pending[identity] = future
            self.states[identity] = response
            self.condition.notify_all()
            return future

    def _poll(self):
        disconnected = None
        while True:
            with self.condition:
                if self.closed:
                    return
                identities = [identity for identity, future in self.pending.items() if not future.done()]
                if not identities:
                    self.condition.wait(timeout=0.5)
                    continue
            try:
                health = service_status(self.socket_path)
                if self.mode == "weighted":
                    if health.get("mode") != self.mode or health.get("cpu_ids") != self.health["cpu_ids"]:
                        raise RuntimeError("Shared CPU allocation changed after service recovery")
                    if self.config["problem"] in AHC_PROBLEMS:
                        previous, current = self.health["ahc_identity"], health.get("ahc_identity", {})
                        if any(previous[key] != current.get(key) for key in ("benchmark", "tools", "dependencies")):
                            raise RuntimeError("AHC evaluator identity changed after service recovery")
                states = {}
                for index in range(0, len(identities), 4096):
                    states.update(rpc(self.socket_path, {"action": "states", "namespace": self.namespace,
                                                         "identities": identities[index:index + 4096]}))
                disconnected = None
                for identity, state in states.items():
                    with self.condition:
                        self.states[identity] = state
                        future = self.pending.get(identity)
                    if future is None or future.done():
                        continue
                    if state["state"] == "missing":
                        self._complete(future, error=RuntimeError("Shared evaluator lost a durable request; refusing to silently rerun it"))
                    elif state["state"] in {"done", "failed", "cancelled"}:
                        response = rpc(self.socket_path, {"action": "result", "namespace": self.namespace,
                                                         "identity": identity})
                        if "error" in response:
                            self._complete(future, error=RuntimeError(response["error"]))
                        else:
                            from problems.base import RewardResult
                            self._complete(future, result=RewardResult(**response["reward"]))
                now = time.monotonic()
                if now - self.last_report >= self.interval:
                    queued = sum(state["state"] == "queued" for state in states.values())
                    active = sum(state["state"] == "running" for state in states.values())
                    verifying = sum(state.get("phase") == "verifying" and state["state"] == "running"
                                    for state in states.values())
                    capacity = (f"{self.cpu_count} shared CPUs; up to {self.capacity} {self.config['problem']} candidates"
                                if self.mode == "weighted" else f"global capacity {self.capacity}")
                    print(f"[shared-eval] {queued} queued, {active} active ({verifying} verifying); "
                          f"{capacity}", flush=True)
                    self.last_report = now
            except (OSError, TimeoutError) as error:
                if disconnected is None:
                    disconnected = time.monotonic()
                    print(f"[shared-eval] connection interrupted; queued work retained: {error}", flush=True)
                if time.monotonic() - disconnected > 120:
                    self._fail(RuntimeError("Shared evaluator unavailable for 120 seconds; no local fallback was started"))
                    return
            except BaseException as error:
                self._fail(error)
                return
            with self.condition:
                if not self.closed:
                    self.condition.wait(timeout=0.25)

    def _complete(self, future, *, result=None, error=None):
        with self.condition:
            if future.done() or future in self.completing:
                return
            self.completing.add(future)
        try:
            if error is not None:
                future.set_exception(error)
            else:
                future.set_result(result)
        finally:
            with self.condition:
                self.completing.discard(future)
                self.condition.notify_all()

    def _fail(self, error):
        with self.condition:
            self.error = error
            futures = list(self.pending.values())
        for future in futures:
            self._complete(future, error=error)

    def release(self, futures):
        with self.condition:
            self.condition.wait_for(lambda: not self.completing.intersection(futures))
            for identity in list(self.pending):
                if self.pending[identity] in futures and self.pending[identity].done():
                    self.pending.pop(identity)
                    self.states.pop(identity, None)

    def finish(self):
        """The suite, not an individual run, owns the service lifecycle."""

    def close(self):
        with self.condition:
            if self.closed:
                return
            self.closed = True
            self.condition.notify_all()
        self.thread.join(timeout=35)
        self._fail(RuntimeError("Shared evaluation client closed; durable tasks were retained"))
        self.lock_file.close()


class SharedStepPool:
    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.futures = []

    def submit(self, identity, text, parent, final_answer_text=None):
        future = self.evaluator.submit(identity, text, parent, final_answer_text)
        self.futures.append(future)
        return future

    def shutdown(self, wait=True):
        if wait:
            wait_futures(self.futures)
        self.evaluator.release(set(self.futures))
