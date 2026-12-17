"""CPU-only AHC clients: a bounded Ray pool, or one pinned worker per candidate."""

import atexit
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
import uuid

from evaluation.ahc_assets import ROOT, cache_directory
from evaluation.python_environment import evaluation_environment, resolve_evaluation_python
from evaluation.shared_service import receive, send


class AHCDriverError(RuntimeError):
    """A candidate's evaluation driver exited without producing a score."""


def pool_layout(cpu_ids, local_eval_workers, eval_cpus, rollout_count):
    ids = sorted(set(int(cpu) for cpu in cpu_ids))
    if isinstance(eval_cpus, bool) or not isinstance(eval_cpus, int) or eval_cpus < 1:
        raise ValueError("AHC eval_cpus must be a positive integer")
    if len(ids) < eval_cpus:
        raise ValueError(f"AHC eval_cpus={eval_cpus} exceeds the {len(ids)} available logical CPUs")
    workers = (int(local_eval_workers) if local_eval_workers is not None
               else min(len(ids) // eval_cpus, int(rollout_count)))
    if workers < 1:
        raise ValueError("AHC needs at least one candidate worker")
    # Honor the configured candidate count independently of CPU capacity.
    # Ray case tasks share the available CPUs across all candidates.
    return {"workers": workers, "cpu_ids": ids[:workers * eval_cpus]}


def check_environment(python, problem):
    python = resolve_evaluation_python(python)
    result = subprocess.run(
        [python, "-m", "evaluation.ahc_worker", "--check", problem], cwd=ROOT,
        env=evaluation_environment(python), capture_output=True, text=True, timeout=90)
    if result.returncode:
        raise RuntimeError(f"AHC preflight failed in {python}:\n{result.stderr[-6000:]}")
    return json.loads(result.stdout)


def record_identity(directory, identity):
    path = Path(directory) / "ahc.evaluator.json"
    if path.exists():
        previous = json.loads(path.read_text())
        for field in ("benchmark", "tools", "dependencies"):
            if previous[field] != identity[field]:
                raise RuntimeError(f"AHC {field} changed on resume; start a fresh run")
    else:
        path.write_text(json.dumps(identity, indent=2) + "\n")


class AHCConnection:
    """An admitted candidate's connection to the suite's existing case service."""

    job_token = None

    def __init__(self, socket_path, *, budget_s, eval_cpus, job_token=None):
        self.socket_path = Path(socket_path)
        self.budget_s = budget_s
        self.eval_cpus = eval_cpus
        self.job_token = job_token

    def evaluate(self, problem, code, timeout_s):
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
            connection.settimeout(float(timeout_s) + 120)
            connection.connect(str(self.socket_path))
            request = {"problem": problem, "code": code, "timeout_s": timeout_s,
                       "budget_s": self.budget_s, "eval_cpus": self.eval_cpus}
            if self.job_token is not None:
                request["shared_job_token"] = self.job_token
            send(connection, request)
            response = receive(connection)
        if response.get("timeout"):
            raise TimeoutError(response["error"])
        if response.get("driver_failed"):
            raise AHCDriverError(response["error"])
        if "error" in response:
            raise RuntimeError(response["error"])
        return response["result"]


class AHCEvaluator(AHCConnection):
    def __init__(self, python, problem, cpu_ids, workers, *, budget_s=2, eval_cpus=2,
                 cpu_broker_socket=None):
        self.python = resolve_evaluation_python(python)
        self.budget_s = budget_s
        self.eval_cpus = eval_cpus
        self.owner = uuid.uuid4().hex
        # Ray appends session/socket names; launchers may set a very long TMPDIR.
        self.temporary = tempfile.TemporaryDirectory(prefix="hier-ahc-", dir="/tmp")
        self.directory = Path(self.temporary.name)
        self.socket_path = self.directory / "worker.sock"
        self.job_token = None
        self.log_path = ROOT / ".runtime" / "ahc" / f"worker-{self.owner}.log"
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        settings = {"problem": problem, "cpu_ids": list(cpu_ids), "workers": workers, "eval_cpus": eval_cpus,
                    "directory": str(self.directory), "cache": str(cache_directory())}
        if cpu_broker_socket is not None:
            settings["cpu_broker_socket"] = str(cpu_broker_socket)
        settings_path = self.directory / "settings.json"
        settings_path.write_text(json.dumps(settings))
        environment = evaluation_environment(self.python)
        environment.update(TTT_AHC_OWNER=self.owner, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="",
                           ROCR_VISIBLE_DEVICES="", ALE_BENCH_CACHE=settings["cache"])
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            environment[name] = "1"
        self.closed = False
        with self.log_path.open("w") as log:
            self.process = subprocess.Popen(
                [self.python, "-m", "evaluation.ahc_worker", "--serve", str(settings_path)],
                cwd=ROOT, env=environment, stdin=subprocess.PIPE,
                stdout=log, stderr=log, start_new_session=True)
        atexit.register(self.close)
        ready = self.directory / "ready.json"
        deadline = time.monotonic() + 120
        while not ready.is_file():
            if self.process.poll() is not None or time.monotonic() > deadline:
                self.close()
                raise RuntimeError(f"AHC evaluator did not start; see {self.log_path}\n"
                                   + self.log_path.read_text(errors="replace")[-4000:])
            time.sleep(0.05)
        self.identity = json.loads(ready.read_text())

    def evaluate(self, problem, code, timeout_s):
        if self.closed or self.process.poll() is not None:
            raise RuntimeError(f"AHC evaluator exited; see {self.log_path}")
        return super().evaluate(problem, code, timeout_s)

    def close(self):
        if self.closed:
            return
        self.closed = True
        from evaluation.ahc_processes import stop_owned_processes
        try:
            stop_owned_processes("TTT_AHC_OWNER", self.owner, self.process)
        finally:
            try:
                if self.process.poll() is None:
                    try:
                        os.killpg(self.process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                self.process.wait(timeout=10)
            finally:
                self.process.stdin.close()
                self.temporary.cleanup()


def _scratch_roots():
    configured = os.environ.get("TTT_AHC_SCRATCH")
    return (configured,) if configured else ("/dev/shm", "/tmp")


def scratch_root():
    """RAM-backed when it allows execution: upstream fsyncs every case file."""
    for root in _scratch_roots():
        try:
            with tempfile.TemporaryDirectory(prefix="ttt-ahc-probe-", dir=root) as directory:
                probe = Path(directory, "probe")
                probe.write_text("#!/bin/sh\nexit 0\n")
                probe.chmod(0o700)
                subprocess.run([str(probe)], check=True, timeout=10)
            return Path(root)
        except (OSError, subprocess.SubprocessError):
            continue
    raise RuntimeError("AHC needs a writable scratch directory that allows execution: "
                       + ", ".join(_scratch_roots()))


def remove_scratch(token):
    """Also used by the queue for a worker that was killed before its own cleanup."""
    for root in _scratch_roots():
        shutil.rmtree(Path(root, f"ttt-ahc-{token}"), ignore_errors=True)


class AHCDirectEvaluator:
    """Compile and run one candidate's 150 cases, in order, on the caller's CPUs.

    The shared pair queue pins each candidate worker to one whole physical
    core. Everything this evaluator starts inherits that mask, so no second
    scheduler (Ray) decides where a timed case runs.
    """

    job_token = None

    def __init__(self, python, *, budget_s, scratch):
        self.python = resolve_evaluation_python(python)
        self.budget_s = budget_s
        self.scratch = Path(scratch)

    def evaluate(self, problem, code, timeout_s):
        self.scratch.mkdir(parents=True, exist_ok=True)
        request_path, result_path, log_path = (
            self.scratch / name for name in ("request.json", "result.json", "driver.log"))
        cache = str(cache_directory())
        request_path.write_text(json.dumps({
            "problem": problem, "code": code, "budget_s": self.budget_s,
            "cache": cache, "scratch": str(self.scratch / "work")}))
        environment = evaluation_environment(self.python)
        environment.update(CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="",
                           ROCR_VISIBLE_DEVICES="", ALE_BENCH_CACHE=cache)
        try:
            with log_path.open("wb") as log:
                process = subprocess.Popen(
                    [self.python, "-m", "evaluation.ahc_direct", str(request_path), str(result_path)],
                    cwd=ROOT, env=environment, stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL, stderr=log)
                try:
                    process.wait(timeout=timeout_s)
                except subprocess.TimeoutExpired:
                    # The queue reaps the remaining case processes by job token.
                    process.kill()
                    process.wait()
                    raise TimeoutError(
                        f"AHC candidate exceeded its {timeout_s:g}s infrastructure watchdog") from None
            if process.returncode or not result_path.is_file():
                detail = log_path.read_bytes()[-12000:].decode(errors="replace")
                raise AHCDriverError(f"AHC evaluation driver failed (exit {process.returncode})\n{detail}")
            return json.loads(result_path.read_text())
        finally:
            shutil.rmtree(self.scratch, ignore_errors=True)


_evaluators = {}
_lock = threading.Lock()


def get_evaluator(cfg, *, cpu_ids=None, cpu_id=None, workers=None):
    eval_cpus = int(cfg.get("eval_cpus", 2))
    budget_s = float(cfg.get("budget_s", 2))
    if cpu_ids is None:
        if not hasattr(os, "sched_getaffinity"):
            raise RuntimeError("AHC evaluation requires Linux CPU affinity")
        cpu_ids = sorted(os.sched_getaffinity(0)) if cpu_id is None else [cpu_id]
        layout = pool_layout(cpu_ids, cfg.get("local_eval_workers"), eval_cpus,
                             cfg.get("local_eval_workers") or max(1, len(cpu_ids) // eval_cpus))
        cpu_ids, workers = layout["cpu_ids"], layout["workers"]
    python = resolve_evaluation_python(cfg.get("eval_python", "../env_cpp/bin/python3"))
    problem = cfg.get("problem_type") or cfg["problem"]
    key = (os.getpid(), python, problem, tuple(cpu_ids), workers, budget_s, eval_cpus, str(cache_directory()))
    with _lock:
        evaluator = _evaluators.get(key)
        if evaluator is None or evaluator.closed:
            evaluator = _evaluators[key] = AHCEvaluator(python, problem, cpu_ids, workers,
                                                       budget_s=budget_s, eval_cpus=eval_cpus)
        return evaluator
