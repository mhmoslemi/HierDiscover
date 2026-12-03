"""Stream CPU sandboxes into existing Vulcan Slurm allocations over SSH."""

import atexit
import base64
from concurrent.futures import Future
import json
import math
from pathlib import Path
import pickle
import shlex
import subprocess
import threading
import time

from evaluation.vulcan_alerts import VulcanAlerts


_RETRY_INITIAL_S = 2.0
_RETRY_MAX_S = 60.0


class VulcanEvaluationError(RuntimeError):
    """Transport/allocation failure; must not become a program's reward."""


class _VulcanSession:
    """One SSH connection; request failures are isolated from transport failures."""

    def __init__(self, cfg):
        worker = Path(__file__).with_name("vulcan_worker.py").read_text()
        sandbox = Path(__file__).with_name("sandbox.py").read_text()
        self._lock = threading.Lock()
        self._pending = {}
        self._counter = 0
        self._error = None
        self._closed = False
        self._diagnostics = ""
        self._ready = Future()
        self.host = cfg.get("vulcan_host", "Vulcan")
        self.job_ids = list(cfg["vulcan_job_ids"])
        self.timeout_s = cfg["sandbox_timeout_s"]
        self._process = subprocess.Popen(
            ["ssh", "-T", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20",
             "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=3",
             self.host, "python3 -u -c " + shlex.quote(worker)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1)
        self._stderr = threading.Thread(target=self._read_stderr, daemon=True)
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._stderr.start()
        self._reader.start()
        try:
            self._send({"job_ids": self.job_ids,
                        "python": cfg["vulcan_python"],
                        "worker_source": worker, "sandbox_source": sandbox})
            info = self._ready.result(timeout=120 + 30 * (len(self.job_ids) - 1))
            self.capacity = int(info["slots"])
            self.nodes = info["nodes"]
        except BaseException:
            self.close()
            raise

    def _read_stderr(self):
        while True:
            chunk = self._process.stderr.read(4096)
            if not chunk:
                return
            self._diagnostics = (self._diagnostics + chunk)[-8000:]

    def _send(self, message):
        try:
            with self._lock:
                if self._error is not None:
                    raise VulcanEvaluationError(str(self._error))
                if self._closed:
                    raise VulcanEvaluationError("Vulcan evaluator is closed")
                self._process.stdin.write(json.dumps(message) + "\n")
                self._process.stdin.flush()
        except (OSError, ValueError) as error:
            failure = VulcanEvaluationError(f"Vulcan SSH write failed: {error}")
            self._fail(failure)
            raise failure from error

    @property
    def healthy(self):
        with self._lock:
            return not self._closed and self._error is None and self._process.poll() is None

    @property
    def failure_reason(self):
        with self._lock:
            if self._error is not None:
                return str(self._error)
            return f"Vulcan SSH exited {self._process.poll()}: {self._diagnostics}"

    def _fail(self, error):
        with self._lock:
            self._error = error
            pending = list(self._pending.values())
            self._pending.clear()
            if not self._ready.done():
                self._ready.set_exception(VulcanEvaluationError(str(error)))
        for future, _callback in pending:
            # A separate exception avoids accumulating other callers' tracebacks.
            future.set_exception(VulcanEvaluationError(str(error)))

    def _read(self):
        try:
            for line in self._process.stdout:
                event = json.loads(line)
                if event["event"] == "ready":
                    with self._lock:
                        if not self._ready.done():
                            self._ready.set_result(event)
                    continue
                if "id" not in event:
                    raise VulcanEvaluationError(event.get("error", str(event)))
                with self._lock:
                    pending = self._pending.get(event["id"])
                    if pending is None:
                        continue
                    future, callback = pending
                    if event["event"] != "deadline":
                        del self._pending[event["id"]]
                if event["event"] == "deadline":
                    if callback is not None:
                        remaining = event["remaining"]
                        callback(None if remaining is None else time.monotonic() + remaining)
                elif event["event"] == "result":
                    try:
                        future.set_result(pickle.loads(base64.b64decode(event["payload"])))
                    except Exception as error:
                        failure = VulcanEvaluationError(
                            f"Could not decode Vulcan sandbox result: {error}")
                        future.set_exception(failure)
                else:
                    error = VulcanEvaluationError(event["error"])
                    future.set_exception(error)
            if not self._closed:
                self._stderr.join(timeout=2)
                raise VulcanEvaluationError(
                    f"Vulcan SSH disconnected (jobs {self.job_ids}): {self._diagnostics}")
        except Exception as error:
            self._fail(error if isinstance(error, VulcanEvaluationError)
                       else VulcanEvaluationError(str(error)))
            # EOF tells the broker to cancel only this evaluator's job steps.
            try:
                self._process.stdin.close()
            except OSError:
                pass

    def run_code(self, code, entrypoint, timeout_s, max_cpus=2, *, cpu_id=None,
                 memory_limit_bytes=None, on_sandbox_deadline=None,
                 stdout_feedback=False, hard_timeout=False):
        future = Future()
        with self._lock:
            self._counter += 1
            request_id = self._counter
            self._pending[request_id] = (future, on_sandbox_deadline)
        try:
            self._send({"id": request_id, "code": code, "entrypoint": entrypoint,
                        "timeout_s": self.timeout_s if timeout_s is None else timeout_s,
                        "stdout_feedback": stdout_feedback,
                        "hard_timeout": True})
            return future.result()
        finally:
            with self._lock:
                self._pending.pop(request_id, None)
            if on_sandbox_deadline is not None:
                on_sandbox_deadline(None)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                self._process.stdin.close()
            except OSError:
                pass
        self._fail(VulcanEvaluationError("Vulcan evaluator closed"))
        try:
            self._process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
        for thread in (self._reader, self._stderr):
            if thread is not threading.current_thread():
                thread.join(timeout=2)
        self._process.stdout.close()
        self._process.stderr.close()


class VulcanEvaluator:
    """Retry infrastructure failures without turning them into program rewards."""

    def __init__(self, cfg):
        self.host = cfg.get("vulcan_host", "Vulcan")
        self.job_ids = list(cfg["vulcan_job_ids"])
        self._cfg = dict(cfg)
        self._condition = threading.Condition()
        self._closed = threading.Event()
        self._session = None
        self._connecting = False
        self._alerts = VulcanAlerts(self.host, self.job_ids)
        atexit.register(self.close)
        try:
            self._get_session()
        except BaseException:
            self.close()
            raise

    def _get_session(self):
        with self._condition:
            while True:
                if self._closed.is_set():
                    raise VulcanEvaluationError("Vulcan evaluator is closed")
                if self._session is not None and self._session.healthy:
                    return self._session
                if not self._connecting:
                    self._connecting = True
                    previous, self._session = self._session, None
                    break
                self._condition.wait()
        session = None
        try:
            if previous is not None:
                reason = previous.failure_reason
                self._alerts.report("connection", f"{reason}. Reconnecting before submitting more evaluations.",
                                    error_key=reason)
                previous.close()
            delay = _RETRY_INITIAL_S
            attempt = 0
            while not self._closed.is_set():
                try:
                    session = _VulcanSession(self._cfg)
                    break
                except Exception as error:
                    attempt += 1
                    self._alerts.report(
                        "connection",
                        f"Connection attempt {attempt} failed: {error}. "
                        f"Pending evaluations are waiting; retrying in {delay:g}s. "
                        "Check SSH authentication and that the configured Slurm jobs are RUNNING.",
                        error_key=str(error))
                    self._closed.wait(delay)
                    delay = min(_RETRY_MAX_S, delay * 2)
            with self._condition:
                closed = self._closed.is_set()
                if session is not None and not closed:
                    self._session = session
                    self.capacity, self.nodes = session.capacity, session.nodes
            if session is None or closed:
                if session is not None:
                    session.close()
                raise VulcanEvaluationError("Vulcan evaluator is closed")
            if previous is not None or attempt:
                self._alerts.report("connection_recovered", "Connection restored; pending evaluations will resume.")
            return session
        finally:
            with self._condition:
                self._connecting = False
                self._condition.notify_all()

    def run_code(self, code, entrypoint, timeout_s, max_cpus=2, *, cpu_id=None,
                 memory_limit_bytes=None, on_sandbox_deadline=None,
                 stdout_feedback=False, hard_timeout=False):
        delay = _RETRY_INITIAL_S
        attempts = 0
        try:
            while not self._closed.is_set():
                session = self._get_session()
                try:
                    result = session.run_code(
                        code, entrypoint, timeout_s, max_cpus=max_cpus, cpu_id=cpu_id,
                        memory_limit_bytes=memory_limit_bytes,
                        on_sandbox_deadline=on_sandbox_deadline,
                        stdout_feedback=stdout_feedback, hard_timeout=hard_timeout)
                    if attempts:
                        self._alerts.report("worker_recovered", "An interrupted evaluation completed after resubmission.")
                    if not result.get("ok"):
                        error = str(result.get("error", "unknown program error"))
                        self._alerts.report("program", f"Evaluation program failed: {error}", error_key=error)
                    return result
                except VulcanEvaluationError as error:
                    if self._closed.is_set():
                        break
                    attempts += 1
                    category = "worker" if session.healthy else "connection"
                    self._alerts.report(
                        category, f"Evaluation attempt {attempts} interrupted: {error}. "
                        f"Resubmitting the same program in {delay:g}s; its sandbox timeout is unchanged.",
                        error_key=str(error))
                    self._closed.wait(delay)
                    delay = min(_RETRY_MAX_S, delay * 2)
            raise VulcanEvaluationError("Vulcan evaluator is closed")
        finally:
            if on_sandbox_deadline is not None:
                on_sandbox_deadline(None)

    def bind_run(self, run_dir):
        self._alerts.bind_run(run_dir)

    def notify_step_best(self, step, stats, previous):
        value = stats.get("best_seen_raw_score")
        if value is None or not math.isfinite(float(value)):
            return
        value = float(value)
        maximize = bool(stats["result_maximize"])
        if previous is not None and not (value > previous if maximize else value < previous):
            return
        message = (f"Step {step} completed — NEW RUN BEST\n"
                   f"{stats['result_metric_name']}: {value:.9f}")
        if previous is not None:
            message += f"\nPrevious best: {previous:.9f}"
        self._alerts.report("best", message)

    def notify_error_on_exit(self, exception_type, error, traceback):
        try:
            if isinstance(error, Exception):
                self._alerts.fatal(error)
        finally:
            self.close()
            self._alerts.close(wait=True)
        return False

    def close(self):
        with self._condition:
            if self._closed.is_set():
                return
            self._closed.set()
            session, self._session = self._session, None
            self._condition.notify_all()
        if session is not None:
            session.close()
        self._alerts.close()
        atexit.unregister(self.close)


if __name__ == "__main__":
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Check Vulcan evaluation without loading a model")
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    from config_validation import validate_problem_config
    validate_problem_config(cfg, source=args.config, require_complete=False)
    evaluator = VulcanEvaluator(cfg)
    try:
        from concurrent.futures import ThreadPoolExecutor
        code = ("import os,socket,numpy as np\ndef run():\n"
                " return {'job_id':os.environ['SLURM_JOB_ID'],"
                "'node':socket.gethostname(),'cpus':sorted(os.sched_getaffinity(0)),"
                "'numpy_sum':int(np.arange(10).sum())}\n")
        with ThreadPoolExecutor(max_workers=len(evaluator.job_ids)) as pool:
            results = list(pool.map(
                lambda _job: evaluator.run_code(code, "run", 30), evaluator.job_ids))
        print(f"Vulcan jobs {evaluator.job_ids}: {evaluator.capacity} two-CPU slots "
              f"on {evaluator.nodes}")
        for result in results:
            if not result["ok"]:
                raise VulcanEvaluationError(str(result))
            print(json.dumps(result["value"]))
    finally:
        evaluator.close()
