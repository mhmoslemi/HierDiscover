"""One local FIFO for complete CPU evaluations from independent GPU runs.

The broker owns the queue and CPU slots. Each admitted job runs the existing
Problem.compute_reward in a fresh CPU-only process, including its verifier.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import socketserver
import sqlite3
import struct
import subprocess
import sys
import threading
import time
import uuid


PROTOCOL = "shared-evaluation-v1"
MAX_MESSAGE_BYTES = 64 * 1024 * 1024
PAIRED_PROBLEMS = {"ac1", "ac2", "hadamard", "sums_diffs"}
SUPPORTED_PROBLEMS = PAIRED_PROBLEMS | {"erdos", "ahc039"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(canonical(value), encoding="utf-8")
    temporary.replace(path)


def _read_exact(connection, count):
    chunks = bytearray()
    while len(chunks) < count:
        chunk = connection.recv(min(count - len(chunks), 1024 * 1024))
        if not chunk:
            raise ConnectionError("Incomplete shared-evaluator message")
        chunks.extend(chunk)
    return bytes(chunks)


def receive(connection):
    size, = struct.unpack("!I", _read_exact(connection, 4))
    if not 0 < size <= MAX_MESSAGE_BYTES:
        raise ValueError("Shared-evaluator message exceeds the 64 MiB limit")
    return json.loads(_read_exact(connection, size))


def send(connection, value):
    data = canonical(value).encode()
    if len(data) > MAX_MESSAGE_BYTES:
        raise ValueError("Shared-evaluator message exceeds the 64 MiB limit")
    connection.sendall(struct.pack("!I", len(data)) + data)


def cpu_pairs(cpu_ids, workers, *, allowed=None):
    ids = list(cpu_ids)
    if workers < 1 or len(ids) != len(set(ids)) or any(cpu < 0 for cpu in ids):
        raise ValueError("Workers must be positive and evaluation CPU IDs distinct")
    if len(ids) != workers * 2:
        raise ValueError(f"{workers} shared workers require exactly {workers * 2} distinct logical CPUs")
    if allowed is not None and not set(ids) <= set(allowed):
        raise ValueError("Evaluation CPUs are outside the process's allowed CPU set")
    return [tuple(ids[index:index + 2]) for index in range(0, len(ids), 2)]


def _owned_processes(token):
    """Find only children carrying this job's unique inherited marker on Linux."""
    marker = f"TTT_SHARED_JOB_TOKEN={token}".encode()
    owned = []
    for path in Path("/proc").glob("[0-9]*/environ"):
        try:
            if marker in path.read_bytes().split(b"\0"):
                owned.append(int(path.parent.name))
        except (OSError, ValueError):
            pass
    return owned


def stop_job(token, process=None):
    """Reap a job's sandbox groups too; sandboxes create their own sessions."""
    for _ in range(3):
        pids = _owned_processes(token)
        if process is not None and process.poll() is None:
            pids.append(process.pid)
        for pid in set(pids):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if not pids:
            break
        time.sleep(0.03)
    if process is not None:
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Could not reap a shared evaluation worker") from error
    if _owned_processes(token):
        raise RuntimeError("Shared evaluation descendants remain alive; refusing to reuse their CPU slot")


def reap_service_jobs(state_dir):
    """Reap abandoned workers without starting a queue or disturbing a live broker."""
    directory = Path(state_dir)
    if not (directory / "queue.sqlite3").exists():
        return
    with (directory / "broker.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Cannot reap jobs while their evaluator service is running") from None
        with sqlite3.connect(directory / "queue.sqlite3") as database:
            for token, in database.execute("SELECT token FROM jobs WHERE state='running'"):
                stop_job(token)


def _validate_payload(payload):
    if not isinstance(payload, dict) or not isinstance(payload.get("config"), dict):
        raise ValueError("Evaluation request needs a resolved config")
    cfg = payload["config"]
    if cfg.get("problem") not in SUPPORTED_PROBLEMS:
        raise ValueError(f"Shared evaluation supports {sorted(SUPPORTED_PROBLEMS)}")
    expected = 1 if cfg.get("problem") == "ahc039" else 2
    if cfg.get("eval_cpus") != expected:
        raise ValueError(f"Shared {cfg['problem']} evaluations require eval_cpus={expected}")
    timeout = cfg.get("sandbox_timeout_s")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("Each request needs its own positive finite sandbox timeout")
    if not isinstance(payload.get("text"), str) or not isinstance(payload.get("parent"), dict):
        raise ValueError("Evaluation request needs response text and a parent")
    if payload.get("final_answer") is not None and not isinstance(payload["final_answer"], str):
        raise ValueError("Final answer must be text or null")


def execute_payload(payload, pair, status_path=None, *, enforce_affinity=True):
    """The full authoritative path, with no queue time charged to the candidate."""
    _validate_payload(payload)
    if enforce_affinity:
        os.sched_setaffinity(0, set(pair))
        if os.sched_getaffinity(0) != set(pair):
            raise RuntimeError("Cannot enforce the evaluation CPU pair")
    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        os.environ[name] = ""
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[name] = str(payload["config"]["eval_cpus"])
    from problems.base import ParentContext
    from problems.registry import get_problem

    cfg = dict(payload["config"])
    cfg["os_scheduled_cpu_evaluation"] = False
    problem = get_problem(cfg["problem"], cfg)
    if cfg["problem"] == "ahc039":
        from evaluation.ahc import AHCConnection
        problem._evaluator = AHCConnection(
            os.environ["TTT_SHARED_AHC_SOCKET"], budget_s=cfg["budget_s"],
            eval_cpus=cfg["eval_cpus"], job_token=os.environ["TTT_SHARED_JOB_TOKEN"])

    def report(deadline):
        if status_path is not None:
            atomic_json(status_path, {"phase": "running" if deadline is not None else "verifying",
                                      "deadline": deadline})

    result = problem.compute_reward(
        payload["text"], ParentContext(**payload["parent"]), cfg["sandbox_timeout_s"],
        final_answer_text=payload.get("final_answer"), on_sandbox_deadline=report)
    return asdict(result)


def _execute_file(request_path, result_path, status_path, pair):
    try:
        payload = json.loads(Path(request_path).read_text())
        response = {"reward": execute_payload(payload, pair, status_path)}
    except BaseException as error:
        response = {"error": f"{type(error).__name__}: {error}"}
    atomic_json(result_path, response)


class SharedQueue:
    """Durable admission order and exactly one owner for every CPU pair."""

    supported_problems = PAIRED_PROBLEMS

    def __init__(self, state_dir, pairs, *, launch=None, start_dispatch=True):
        self.directory = Path(state_dir).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock_file = (self.directory / "broker.lock").open("a")
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock_file.close()
            raise RuntimeError("Another evaluator owns this queue") from None
        self.pairs = list(pairs)
        self.condition = threading.Condition(threading.RLock())
        self.db = sqlite3.connect(self.directory / "queue.sqlite3", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("""CREATE TABLE IF NOT EXISTS jobs (
            sequence INTEGER PRIMARY KEY AUTOINCREMENT, namespace TEXT NOT NULL,
            identity TEXT NOT NULL, digest TEXT NOT NULL, payload TEXT NOT NULL,
            state TEXT NOT NULL, token TEXT NOT NULL, result TEXT, slot INTEGER,
            submitted REAL NOT NULL, started REAL, finished REAL,
            UNIQUE(namespace, identity))""")
        self.db.execute("CREATE TABLE IF NOT EXISTS retired_namespaces(namespace TEXT PRIMARY KEY)")
        self.db.execute("CREATE INDEX IF NOT EXISTS jobs_state_sequence ON jobs(state,sequence)")
        # An old broker must have released its lock before we touch old workers.
        for row in self.db.execute("SELECT sequence,token,state FROM jobs WHERE state IN ('queued','running')").fetchall():
            if row["state"] == "running":
                stop_job(row["token"])
            result_path = self.directory / f"job-{row['sequence']}.result.json"
            try:
                completed = json.loads(result_path.read_text())
            except (OSError, ValueError):
                continue
            if isinstance(completed, dict) and ("reward" in completed or "error" in completed):
                self.db.execute("UPDATE jobs SET state=?,result=?,payload='',finished=? WHERE sequence=?",
                                ("done" if "reward" in completed else "failed", canonical(completed),
                                 time.time(), row["sequence"]))
                self.db.commit()
                self._clean_files(row["sequence"])
        self.db.execute("UPDATE jobs SET state='queued', slot=NULL WHERE state='running'")
        self.db.commit()
        self.active = {}
        self.stopping = False
        self.failure = None
        self.launch = launch or self._launch
        self.thread = threading.Thread(target=self._dispatch, name="shared-eval-dispatch", daemon=True)
        if start_dispatch:
            self.thread.start()

    def health(self):
        with self.condition:
            counts = dict(self.db.execute("SELECT state,COUNT(*) FROM jobs GROUP BY state").fetchall())
            return {"protocol": PROTOCOL, "workers": len(self.pairs), "cpu_count": 2 * len(self.pairs),
                    "mode": "pairs", "supported_problems": sorted(self.supported_problems),
                    "cpu_ids": [cpu for pair in self.pairs for cpu in pair],
                    "queued": counts.get("queued", 0), "running": counts.get("running", 0),
                    "failure": self.failure}

    def submit(self, namespace, identity, payload):
        if (not isinstance(namespace, str) or not namespace or len(namespace) > 128
                or not isinstance(identity, str) or not identity or len(identity) > 200):
            raise ValueError("Invalid run or candidate identity")
        _validate_payload(payload)
        if payload["config"]["problem"] not in self.supported_problems:
            raise ValueError(f"This service supports {sorted(self.supported_problems)}")
        encoded = canonical(payload)
        digest = hashlib.sha256(encoded.encode()).hexdigest()
        with self.condition:
            if self.failure or self.stopping:
                raise RuntimeError(self.failure or "Evaluator is stopping")
            if self.db.execute("SELECT 1 FROM retired_namespaces WHERE namespace=?", (namespace,)).fetchone():
                raise RuntimeError("This evaluation attempt was retired")
            row = self.db.execute("SELECT * FROM jobs WHERE namespace=? AND identity=?",
                                  (namespace, identity)).fetchone()
            if row is not None:
                if row["digest"] != digest:
                    raise ValueError("An evaluation identity was reused with different inputs")
                return {"sequence": row["sequence"], "state": row["state"]}
            cursor = self.db.execute(
                "INSERT INTO jobs(namespace,identity,digest,payload,state,token,submitted) VALUES(?,?,?,?,?,?,?)",
                (namespace, identity, digest, encoded, "queued", uuid.uuid4().hex, time.time()))
            self.db.commit()
            self.condition.notify_all()
            return {"sequence": cursor.lastrowid, "state": "queued"}

    def states(self, namespace, identities):
        if not isinstance(identities, list) or len(identities) > 4096:
            raise ValueError("Invalid evaluation status request")
        with self.condition:
            result = {}
            for identity in identities:
                row = self.db.execute(
                    "SELECT sequence,state,slot FROM jobs WHERE namespace=? AND identity=?",
                    (namespace, identity)).fetchone()
                if row is None:
                    result[identity] = {"state": "missing"}
                    continue
                record = dict(row)
                if row["state"] == "running":
                    path = self.directory / f"job-{row['sequence']}.status.json"
                    try:
                        record.update(json.loads(path.read_text()))
                    except (OSError, ValueError):
                        pass
                result[identity] = record
            return result

    def result(self, namespace, identity):
        with self.condition:
            row = self.db.execute("SELECT state,result FROM jobs WHERE namespace=? AND identity=?",
                                  (namespace, identity)).fetchone()
            if row is None or row["state"] not in {"done", "failed", "cancelled"}:
                raise ValueError("Evaluation result is not ready")
            return json.loads(row["result"])

    def cancel(self, namespace):
        with self.condition:
            self.db.execute("INSERT OR IGNORE INTO retired_namespaces(namespace) VALUES(?)", (namespace,))
            error = canonical({"error": "Evaluation attempt cancelled"})
            rows = self.db.execute("SELECT sequence,token FROM jobs WHERE namespace=? AND state='running'",
                                   (namespace,)).fetchall()
            for row in rows:
                for slot, (sequence, process, _deadline) in list(self.active.items()):
                    if sequence == row["sequence"]:
                        stop_job(row["token"], process)
                        self._release_resources(row)
                        del self.active[slot]
            sequences = [row[0] for row in self.db.execute(
                "SELECT sequence FROM jobs WHERE namespace=? AND state IN ('queued','running')", (namespace,))]
            self.db.execute("UPDATE jobs SET state='cancelled',result=?,payload='',finished=? "
                            "WHERE namespace=? AND state IN ('queued','running')",
                            (error, time.time(), namespace))
            self.db.commit()
            for sequence in sequences:
                self._clean_files(sequence)
            self.condition.notify_all()
        return {"cancelled": True}

    def _clean_files(self, sequence):
        for suffix in ("request.json", "result.json", "status.json", "worker.log"):
            (self.directory / f"job-{sequence}.{suffix}").unlink(missing_ok=True)

    def _release_resources(self, row, response=None):
        """Called only after the candidate's process tree has been reaped."""

    def _worker_environment(self, row):
        return {}

    def _launch(self, row, pair):
        request = self.directory / f"job-{row['sequence']}.request.json"
        result = self.directory / f"job-{row['sequence']}.result.json"
        status = self.directory / f"job-{row['sequence']}.status.json"
        request.write_text(row["payload"], encoding="utf-8")
        result.unlink(missing_ok=True)
        status.unlink(missing_ok=True)
        environment = dict(os.environ, CUDA_VISIBLE_DEVICES="", HIP_VISIBLE_DEVICES="",
                           ROCR_VISIBLE_DEVICES="", TTT_SHARED_JOB_TOKEN=row["token"])
        environment.update(self._worker_environment(row))
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                     "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
            environment[name] = str(json.loads(row["payload"])["config"]["eval_cpus"])
        command = [sys.executable, "-m", "evaluation.shared_service", "--execute", str(request),
                   "--result", str(result), "--status", str(status), "--cpu-ids", ",".join(map(str, pair))]
        log = (self.directory / f"job-{row['sequence']}.worker.log").open("ab")
        try:
            return subprocess.Popen(command, cwd=Path(__file__).resolve().parents[1], env=environment,
                                    stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        finally:
            log.close()

    def _collect_completed(self):
        for slot, (sequence, process, deadline) in list(self.active.items()):
            code = process.poll()
            if code is None and time.monotonic() < deadline:
                continue
            row = self.db.execute("SELECT * FROM jobs WHERE sequence=?", (sequence,)).fetchone()
            stop_job(row["token"], process)
            path = self.directory / f"job-{sequence}.result.json"
            try:
                response = json.loads(path.read_text())
            except (OSError, ValueError):
                response = {"error": "Evaluation worker exceeded its infrastructure watchdog"
                            if code is None else f"Evaluation worker exited without a result (status {code})"}
            self._release_resources(row, response)
            state = "done" if "reward" in response else "failed"
            self.db.execute("UPDATE jobs SET state=?,result=?,payload='',finished=? WHERE sequence=?",
                            (state, canonical(response), time.time(), sequence))
            self.db.commit()
            self._clean_files(sequence)
            del self.active[slot]

    def _dispatch(self):
        try:
            while True:
                with self.condition:
                    if self.stopping:
                        return
                    self._collect_completed()
                    for slot, pair in enumerate(self.pairs):
                        if slot in self.active:
                            continue
                        row = self.db.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY sequence LIMIT 1").fetchone()
                        if row is None:
                            break
                        self.db.execute("UPDATE jobs SET state='running',slot=?,started=? WHERE sequence=?",
                                        (slot, time.time(), row["sequence"]))
                        self.db.commit()
                        try:
                            process = self.launch(row, pair)
                            config = json.loads(row["payload"])["config"]
                            # Candidate time + the *separate* AC1 verifier + startup/serialization.
                            verification = min(1800, float(config.get("verification_timeout_s", 1800))) if config["problem"] == "ac1" else 0
                            # AC2's authoritative np.convolve scorer has no
                            # timeout in the existing local pipeline. Its
                            # candidate is still timed by run_code itself.
                            deadline = (float("inf") if config["problem"] == "ac2" else
                                        time.monotonic() + float(config["sandbox_timeout_s"]) + verification + 120)
                            self.active[slot] = (row["sequence"], process, deadline)
                        except Exception as error:
                            self.db.execute("UPDATE jobs SET state='failed',result=?,payload='',finished=? WHERE sequence=?",
                                            (canonical({"error": f"Cannot start evaluator: {error}"}), time.time(), row["sequence"]))
                            self.db.commit()
                            self._clean_files(row["sequence"])
                    self.condition.wait(timeout=0.1)
        except BaseException as error:
            with self.condition:
                self.failure = f"Shared evaluator dispatch failed: {type(error).__name__}: {error}"

    def close(self):
        with self.condition:
            self.stopping = True
            self.condition.notify_all()
        if self.thread.ident is not None:
            self.thread.join(timeout=10)
        with self.condition:
            for sequence, process, _deadline in self.active.values():
                row = self.db.execute("SELECT * FROM jobs WHERE sequence=?", (sequence,)).fetchone()
                stop_job(row["token"], process)
                self._release_resources(row)
            self.active.clear()
            self.db.execute("UPDATE jobs SET state='queued',slot=NULL WHERE state='running'")
            self.db.commit()
            self.db.close()
            self.lock_file.close()


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(30)
        try:
            request = receive(self.request)
            action = request.get("action")
            broker = self.server.broker
            if action == "health":
                response = broker.health()
            elif action == "submit":
                response = broker.submit(request["namespace"], request["identity"], request["payload"])
            elif action == "states":
                response = broker.states(request["namespace"], request["identities"])
            elif action == "result":
                response = broker.result(request["namespace"], request["identity"])
            elif action == "cancel":
                response = broker.cancel(request["namespace"])
            elif action == "cpu_lease" and hasattr(broker, "cpu_lease"):
                response = broker.cpu_lease(request["token"], request["lease"], request["pid"])
            elif action == "cpu_release" and hasattr(broker, "cpu_release"):
                response = broker.cpu_release(request["token"], request["lease"])
            elif action == "retire_task" and hasattr(broker, "retire_task"):
                response = broker.retire_task(request["problem"])
            else:
                raise ValueError("Unknown shared evaluator action")
            send(self.request, {"ok": response})
        except Exception as error:
            try:
                send(self.request, {"error": f"{type(error).__name__}: {error}"})
            except (OSError, ValueError):
                pass


class SharedServer(socketserver.ThreadingUnixStreamServer):
    daemon_threads = True
    request_queue_size = 512

    def __init__(self, socket_path, broker):
        self.broker = broker
        super().__init__(str(socket_path), _Handler)
        os.chmod(socket_path, 0o600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket")
    parser.add_argument("--state-dir")
    parser.add_argument("--workers", type=int, default=75)
    parser.add_argument("--cpu-ids", required=True)
    parser.add_argument("--cpu-budget", type=int,
                        help="Weighted evaluation CPU budget; requires --task-configs.")
    parser.add_argument("--task-configs", type=Path,
                        help="Immutable JSON evaluation settings written by the suite.")
    parser.add_argument("--execute", help=argparse.SUPPRESS)
    parser.add_argument("--result", help=argparse.SUPPRESS)
    parser.add_argument("--status", help=argparse.SUPPRESS)
    args = parser.parse_args()
    ids = [int(value) for value in args.cpu_ids.split(",")]
    if args.execute:
        _execute_file(args.execute, args.result, args.status, ids)
        return
    if not args.socket or not args.state_dir:
        parser.error("--socket and --state-dir are required")
    if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
        parser.error("The shared evaluator requires Linux CPU affinity")
    if args.cpu_budget is None:
        pairs = cpu_pairs(ids, args.workers, allowed=os.sched_getaffinity(0))
    elif (args.cpu_budget < 2 or len(ids) != args.cpu_budget or len(set(ids)) != len(ids)
          or not set(ids) <= os.sched_getaffinity(0) or not args.task_configs):
        parser.error("Weighted evaluation needs distinct allowed CPUs matching --cpu-budget and --task-configs")
    path = Path(args.socket).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    # Never unlink a live service's socket, even with a different state directory.
    if path.exists():
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
            try:
                probe.connect(str(path))
            except (ConnectionRefusedError, FileNotFoundError):
                path.unlink(missing_ok=True)
            else:
                parser.error(f"A service already owns {path}")
    ahc_evaluator = None
    if args.cpu_budget is not None:
        from evaluation.weighted_queue import WeightedQueue
        configs = json.loads(args.task_configs.read_text())
        reap_service_jobs(args.state_dir)
        if "ahc039" in configs:
            from evaluation.ahc import AHCEvaluator
            cfg = configs["ahc039"]
            ahc_evaluator = AHCEvaluator(
                cfg["eval_python"], "ahc039", ids, min(4, cfg["local_eval_workers"]),
                budget_s=cfg["budget_s"], eval_cpus=cfg["eval_cpus"], cpu_broker_socket=path)
        try:
            broker = WeightedQueue(args.state_dir, ids, configs,
                                   ahc_evaluator=ahc_evaluator)
        except BaseException:
            if ahc_evaluator is not None:
                ahc_evaluator.close()
            raise
    else:
        broker = SharedQueue(args.state_dir, pairs)
    stopping = threading.Event()
    try:
        with SharedServer(path, broker) as server:
            server.timeout = 0.5
            previous = {sig: signal.signal(sig, lambda *_: stopping.set()) for sig in (signal.SIGINT, signal.SIGTERM)}
            try:
                print(canonical({"ready": str(path), **broker.health()}), flush=True)
                while not stopping.is_set() and not broker.failure:
                    server.handle_request()
                if broker.failure:
                    raise RuntimeError(broker.failure)
            finally:
                for sig, handler in previous.items():
                    signal.signal(sig, handler)
    finally:
        try:
            broker.close()
        finally:
            if ahc_evaluator is not None:
                ahc_evaluator.close()
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
