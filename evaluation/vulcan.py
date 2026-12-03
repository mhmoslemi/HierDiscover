"""Stream CPU sandboxes into existing Vulcan Slurm allocations over SSH."""

import atexit
import base64
from concurrent.futures import Future
import json
from pathlib import Path
import pickle
import shlex
import subprocess
import threading
import time


class VulcanEvaluationError(RuntimeError):
    """Transport/allocation failure; must not become a program's reward."""


class VulcanEvaluator:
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
        atexit.register(self.close)
        try:
            self._send({"job_ids": self.job_ids,
                        "python": cfg["vulcan_python"],
                        "worker_source": worker, "sandbox_source": sandbox})
            info = self._ready.result(timeout=120 + 30 * (len(self.job_ids) - 1))
            self.capacity = int(info["slots"])
            self.nodes = info["nodes"]
        except Exception:
            self.close()
            raise

    def _read_stderr(self):
        while True:
            chunk = self._process.stderr.read(4096)
            if not chunk:
                return
            self._diagnostics = (self._diagnostics + chunk)[-8000:]

    def _send(self, message):
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._closed:
                raise VulcanEvaluationError("Vulcan evaluator is closed")
            try:
                self._process.stdin.write(json.dumps(message) + "\n")
                self._process.stdin.flush()
            except (OSError, ValueError) as error:
                raise VulcanEvaluationError(f"Vulcan SSH write failed: {error}") from error

    def _fail(self, error):
        with self._lock:
            self._error = error
            pending = list(self._pending.values())
            self._pending.clear()
        if not self._ready.done():
            self._ready.set_exception(error)
        for future, _callback in pending:
            future.set_exception(error)

    def _read(self):
        try:
            for line in self._process.stdout:
                event = json.loads(line)
                if event["event"] == "ready":
                    self._ready.set_result(event)
                    continue
                if "id" not in event:
                    raise VulcanEvaluationError(event.get("error", str(event)))
                with self._lock:
                    future, callback = self._pending[event["id"]]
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
                        raise failure from error
                else:
                    error = VulcanEvaluationError(event["error"])
                    future.set_exception(error)
                    raise error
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
