"""Shipped stdlib-only broker and persistent Slurm workers."""

import base64
from collections import deque
import io
import json
import os
from pathlib import Path
import pickle
from queue import Queue
import secrets
import selectors
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time

HEARTBEAT_S = 10.0
WORKER_CONTACT_S = 45.0
FINALIZATION_S = 120.0
STARTUP_S = 120.0
CHUNK = 64 * 1024


def private_json(path, value):
    temporary = path.with_suffix(".tmp")
    descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w") as output:
        json.dump(value, output)
    temporary.replace(path)


def stop_step(process):
    """Cancel only this launcher's step without allocating cleanup threads."""
    if process is None or process.poll() is not None:
        return
    for signum, grace in ((signal.SIGINT, 3), (signal.SIGKILL, 2)):
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            pass


def worker(config_path):
    import importlib

    importlib.import_module("numpy")
    importlib.import_module("scipy")
    config = json.loads(Path(config_path).read_text())
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) != 2:
        raise RuntimeError(f"Slurm must bind each worker to two CPUs, got {cpus}")
    cores = []
    for cpu in cpus:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        cores.append(tuple((topology / name).read_text().strip()
                           for name in ("physical_package_id", "core_id")))
    if len(set(cores)) != 2:
        raise RuntimeError("Slurm assigned two SMT threads of the same physical core")

    namespace = {"__name__": "vulcan_sandbox"}
    exec(compile(Path(config["sandbox_path"]).read_text(), "sandbox.py", "exec"), namespace)
    connection = socket.create_connection((config["host"], config["port"]), timeout=WORKER_CONTACT_S)
    incoming = Queue(maxsize=1)
    stopped = threading.Event()

    def send(event, payload=None):
        connection.sendall(json.dumps(event).encode() + b"\n")
        if payload is not None:
            connection.sendall(payload)

    def listen():
        # This compute-side monitor interrupts run_code so its finally block
        # kills the candidate process group if the owning broker disappears.
        try:
            with connection.makefile("rb") as stream:
                for line in stream:
                    event = json.loads(line)
                    if event.get("event") != "heartbeat":
                        incoming.put_nowait(event)
        finally:
            if not stopped.is_set():
                os.kill(os.getpid(), signal.SIGTERM)

    try:
        send({"event": "hello", "token": config["token"], "job_id": config["job_id"],
              "rank": int(os.environ["SLURM_PROCID"]), "node": socket.gethostname(),
              "cpus": cpus, "step": os.environ.get("SLURM_STEP_ID")})
        threading.Thread(target=listen, daemon=True).start()
        while True:
            request = incoming.get()
            request_id = request.pop("id")

            def deadline(value):
                send({"event": "deadline", "id": request_id, "remaining":
                      None if value is None else max(0.0, value - time.monotonic())})

            try:
                result = namespace["run_code"](**request, max_cpus=2, cpu_id=None,
                                               on_sandbox_deadline=deadline)
                payload = base64.b64encode(pickle.dumps(result, protocol=4))
                send({"event": "result", "id": request_id, "size": len(payload)}, payload)
            except Exception as error:
                send({"event": "error", "id": request_id, "error": str(error)})
    finally:
        stopped.set()
        connection.close()


class Output:
    """Stream complete JSON events, spooling large result bodies out of RAM."""

    def __init__(self):
        self.streams = deque()
        self.buffer = b""

    def event(self, event):
        self.streams.append(io.BytesIO(json.dumps(event).encode() + b"\n"))

    def result(self, request_id, body):
        prefix = '{"event":"result","id":' + str(request_id) + ',"payload":"'
        self.streams.append(io.BytesIO(prefix.encode()))
        body.seek(0)
        self.streams.append(body)
        self.streams.append(io.BytesIO(b'"}\n'))

    def flush(self, descriptor):
        while self.streams:
            if not self.buffer:
                self.buffer = self.streams[0].read(CHUNK)
                if not self.buffer:
                    self.streams.popleft().close()
                    continue
            try:
                written = os.write(descriptor, self.buffer)
            except BlockingIOError:
                return
            self.buffer = self.buffer[written:]
            return

    def close(self):
        while self.streams:
            self.streams.popleft().close()


class Rank:
    def __init__(self, connection):
        self.connection = connection
        self.pool = None
        self.rank = None
        self.node = None
        self.cpus = None
        self.request = None
        self.expires = time.monotonic() + WORKER_CONTACT_S
        self.input = bytearray()
        self.output = bytearray()
        self.body = None
        self.remaining = 0


class Pool:
    def __init__(self, job, directory):
        self.job = job
        self.path = directory / f"pool-{job['id']}.json"
        self.process = None
        self.ranks = set()
        self.token = None
        self.diagnostics = bytearray()
        self.retry_at = 0.0
        self.delay = 2.0
        self.started = 0.0
        self.complete = False


class Broker:
    def __init__(self, config, jobs, directory):
        self.config = config
        self.directory = directory
        self.jobs = jobs
        self.capacity = sum(job["slots"] for job in jobs)
        self.pools = [Pool(job, directory) for job in jobs]
        self.selector = selectors.DefaultSelector()
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        host = socket.gethostbyname(socket.gethostname())
        self.listener.bind((host, 0))
        self.listener.listen(self.capacity)
        self.listener.setblocking(False)
        self.address = self.listener.getsockname()
        self.selector.register(self.listener, selectors.EVENT_READ, ("accept", None))
        self.connections = set()
        self.idle = deque()
        self.next_pool = 0
        self.waiting = deque()
        self.input = bytearray()
        self.output = Output()
        self.ready = False
        self.heartbeat_at = time.monotonic()
        self.stdout = sys.stdout.fileno()
        self.stdin = sys.stdin.fileno()
        os.set_blocking(self.stdout, False)
        os.set_blocking(self.stdin, False)
        self.env = {key: value for key, value in os.environ.items()
                    if not key.startswith(("SLURM_", "SRUN_", "SBATCH_"))}
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            self.env[key] = "1"

    def watch(self, stream, events, data):
        try:
            self.selector.get_key(stream)
        except KeyError:
            if events:
                self.selector.register(stream, events, data)
        else:
            if events:
                self.selector.modify(stream, events, data)
            else:
                self.selector.unregister(stream)

    def launch(self, pool):
        pool.token = secrets.token_hex(24)
        pool.diagnostics.clear()
        private_json(pool.path, {"host": self.address[0], "port": self.address[1],
                                "token": pool.token, "job_id": pool.job["id"],
                                "sandbox_path": str(self.directory / "sandbox.py")})
        job = pool.job
        command = ["srun", f"--jobid={job['id']}", "--exact", f"--nodes={job['nodes_count']}",
                   f"--ntasks={job['slots']}", "--cpus-per-task=2", "--hint=nomultithread",
                   "--cpu-bind=threads", "--mpi=none", "--mem=0", "--gres=none",
                   "--kill-on-bad-exit=1", "--quit-on-interrupt", "--unbuffered", "--input=none",
                   self.config["python"], "-u", str(self.directory / "worker.py"), "worker", str(pool.path)]
        pool.process = subprocess.Popen(command, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                        env=self.env, start_new_session=True)
        pool.started = time.monotonic()
        for stream in (pool.process.stdout, pool.process.stderr):
            os.set_blocking(stream.fileno(), False)
            self.selector.register(stream, selectors.EVENT_READ, ("diagnostic", pool))

    def drop_rank(self, rank):
        self.connections.discard(rank)
        if rank.pool is not None:
            rank.pool.ranks.discard(rank)
        self.idle = deque(other for other in self.idle if other is not rank)
        self.watch(rank.connection, 0, None)
        rank.connection.close()
        if rank.body is not None:
            rank.body.close()

    def restart(self, pool, error):
        message = (f"Slurm job {pool.job['id']} persistent pool failed: {error}; "
                   + pool.diagnostics.decode(errors="replace")[-4000:])
        self.output.event({"event": "notice", "category": "worker", "message": message})
        for rank in list(pool.ranks):
            if rank.request is not None:
                self.output.event({"event": "error", "id": rank.request["id"], "error": message})
                rank.request = None
            self.drop_rank(rank)
        process, pool.process = pool.process, None
        if process is not None:
            stop_step(process)
            for stream in (process.stdout, process.stderr):
                self.watch(stream, 0, None)
                stream.close()
        pool.retry_at = time.monotonic() + pool.delay
        pool.delay = min(60.0, pool.delay * 2)
        pool.complete = False

    def terminal(self, rank):
        rank.request = None
        rank.expires = float("inf")
        self.idle.append(rank)

    def event(self, rank, event):
        kind = event["event"]
        if rank.pool is None:
            if kind != "hello":
                raise RuntimeError("Worker did not identify itself")
            pool = next((pool for pool in self.pools
                         if pool.job["id"] == event.get("job_id") and pool.token == event.get("token")), None)
            if pool is None or pool.process is None:
                raise RuntimeError("Stale or unauthenticated worker")
            index, node, cpus = event["rank"], event["node"], event["cpus"]
            if not isinstance(index, int) or not 0 <= index < pool.job["slots"] or len(set(cpus)) != 2:
                raise RuntimeError("Invalid worker rank or CPU binding")
            for other in self.connections:
                if other is rank or other.pool is None:
                    continue
                if other.pool is pool and other.rank == index:
                    raise RuntimeError("Duplicate Slurm rank")
                if other.node == node and set(other.cpus) & set(cpus):
                    raise RuntimeError("Slurm worker CPU bindings overlap")
            rank.pool, rank.rank, rank.node, rank.cpus = pool, index, node, cpus
            pool.ranks.add(rank)
            self.terminal(rank)
            return
        if rank.request is None or event.get("id") != rank.request["id"]:
            raise RuntimeError("Worker response does not match its assigned request")
        if kind == "deadline":
            remaining = event["remaining"]
            rank.expires = time.monotonic() + FINALIZATION_S + (0 if remaining is None else max(0.0, float(remaining)))
            self.output.event(event)
        elif kind == "result":
            size = event["size"]
            if not isinstance(size, int) or size < 0:
                raise RuntimeError("Invalid result length")
            rank.body = tempfile.SpooledTemporaryFile(max_size=1024 * 1024)
            rank.remaining = size
        elif kind == "error":
            self.output.event(event)
            self.terminal(rank)
        else:
            raise RuntimeError(f"Unknown worker event: {kind}")

    def receive(self, rank):
        chunk = rank.connection.recv(CHUNK)
        if not chunk:
            raise RuntimeError("Persistent worker disconnected")
        rank.input.extend(chunk)
        while rank.input or rank.body is not None:
            if rank.body is not None:
                count = min(rank.remaining, len(rank.input))
                rank.body.write(rank.input[:count])
                del rank.input[:count]
                rank.remaining -= count
                if rank.remaining:
                    break
                self.output.result(rank.request["id"], rank.body)
                rank.body = None
                self.terminal(rank)
            else:
                newline = rank.input.find(b"\n")
                if newline < 0:
                    if len(rank.input) > CHUNK:
                        raise RuntimeError("Worker header exceeded protocol bound")
                    break
                event = json.loads(rank.input[:newline])
                del rank.input[:newline + 1]
                self.event(rank, event)

    def schedule(self):
        while self.waiting and self.idle:
            rank = None
            for _ in self.pools:
                pool = self.pools[self.next_pool]
                self.next_pool = (self.next_pool + 1) % len(self.pools)
                rank = next((candidate for candidate in self.idle if candidate.pool is pool), None)
                if rank is not None:
                    break
            if rank is None:
                return
            self.idle.remove(rank)
            rank.request = self.waiting.popleft()
            rank.output.extend(json.dumps(rank.request).encode() + b"\n")
            rank.expires = time.monotonic() + STARTUP_S

    def run(self):
        try:
            while True:
                now = time.monotonic()
                for pool in self.pools:
                    if pool.process is None and now >= pool.retry_at:
                        try:
                            self.launch(pool)
                        except Exception as error:
                            self.restart(pool, error)
                    elif pool.process is not None:
                        if pool.process.poll() is not None:
                            for stream in (pool.process.stdout, pool.process.stderr):
                                try:
                                    pool.diagnostics.extend(os.read(stream.fileno(), CHUNK))
                                except (BlockingIOError, OSError):
                                    pass
                            self.restart(pool, f"srun exited {pool.process.returncode}")
                        elif len(pool.ranks) == pool.job["slots"]:
                            pool.complete = True
                            pool.delay = 2.0
                        elif now - pool.started > STARTUP_S:
                            self.restart(pool, "workers did not connect before startup deadline")
                if not self.ready and all(pool.complete for pool in self.pools):
                    self.ready = True
                    self.output.event({"event": "ready", "slots": self.capacity,
                                       "nodes": "; ".join(job["nodes"] for job in self.jobs),
                                       "heartbeat_interval_s": HEARTBEAT_S})
                if now >= self.heartbeat_at:
                    self.output.event({"event": "heartbeat"})
                    for rank in self.connections:
                        rank.output.extend(b'{"event":"heartbeat"}\n')
                    self.heartbeat_at = now + HEARTBEAT_S
                for rank in list(self.connections):
                    if rank not in self.connections:
                        continue
                    if now > rank.expires:
                        if rank.pool is None:
                            self.drop_rank(rank)
                        else:
                            self.restart(rank.pool, "worker missed its launch/result deadline")
                self.schedule()
                backpressure = len(self.output.streams) > self.capacity * 6
                if len(self.output.streams) > self.capacity * 12:
                    raise RuntimeError("Client stopped consuming Vulcan responses")
                # Always drain control input: queue pressure must not hide EOF.
                self.watch(self.stdin, selectors.EVENT_READ, ("stdin", None))
                self.watch(self.stdout, selectors.EVENT_WRITE if self.output.streams else 0, ("stdout", None))
                for rank in self.connections:
                    events = (0 if backpressure else selectors.EVENT_READ) | (selectors.EVENT_WRITE if rank.output else 0)
                    self.watch(rank.connection, events, ("rank", rank))
                while b"\n" in self.input:
                    line, _, rest = self.input.partition(b"\n")
                    self.input = bytearray(rest)
                    event = json.loads(line)
                    if event.get("event") == "close":
                        return
                    if len(self.waiting) >= self.capacity:
                        self.output.event({"event": "error", "id": event["id"],
                                           "error": "Vulcan request queue is full; retry after a worker is free"})
                    else:
                        self.waiting.append(event)
                for key, mask in self.selector.select(timeout=0.5):
                    kind, owner = key.data
                    if kind == "stdin":
                        chunk = os.read(self.stdin, CHUNK)
                        if not chunk:
                            return
                        self.input.extend(chunk)
                    elif kind == "stdout":
                        self.output.flush(self.stdout)
                    elif kind == "accept":
                        connection, _ = self.listener.accept()
                        connection.setblocking(False)
                        self.connections.add(Rank(connection))
                    elif kind == "diagnostic":
                        if owner.process is None or key.fileobj.closed:
                            continue
                        chunk = os.read(key.fd, CHUNK)
                        owner.diagnostics.extend(chunk)
                        del owner.diagnostics[:-8000]
                        if not chunk:
                            self.watch(key.fileobj, 0, None)
                    elif kind == "rank":
                        rank = owner
                        if rank not in self.connections:
                            continue
                        try:
                            if mask & selectors.EVENT_WRITE and rank.output:
                                sent = rank.connection.send(rank.output[:CHUNK])
                                del rank.output[:sent]
                            if mask & selectors.EVENT_READ:
                                self.receive(rank)
                        except BlockingIOError:
                            pass
                        except Exception as error:
                            if rank.pool is None:
                                self.drop_rank(rank)
                            else:
                                self.restart(rank.pool, error)
        finally:
            for rank in list(self.connections):
                self.drop_rank(rank)
            for pool in self.pools:
                if pool.process is not None and pool.process.poll() is None:
                    try:
                        os.killpg(pool.process.pid, signal.SIGINT)
                    except ProcessLookupError:
                        pass
            for pool in self.pools:
                stop_step(pool.process)
                if pool.process is not None:
                    for stream in (pool.process.stdout, pool.process.stderr):
                        stream.close()
            self.output.close()
            self.listener.close()
            self.selector.close()


def broker():
    import re

    config = json.loads(sys.stdin.readline())
    jobs = []
    for job_id in config["job_ids"]:
        output = subprocess.check_output(["scontrol", "show", "job", str(job_id), "-o"], text=True, timeout=30)
        job = dict(re.findall(r"(\S+?)=(\S+)", output))
        if job.get("JobState") != "RUNNING" or not job.get("UserId", "").endswith(f"({os.getuid()})"):
            raise RuntimeError(f"Vulcan job {job_id} must be RUNNING and belong to this SSH user")
        slots = int(job["NumCPUs"]) // 2
        if slots < 1:
            raise RuntimeError(f"Vulcan job {job_id} needs at least two CPUs")
        jobs.append({"id": job_id, "slots": slots, "cpus": int(job["NumCPUs"]),
                     "nodes_count": int(job["NumNodes"]), "nodes": job["NodeList"]})
    config["python"] = os.path.expandvars(os.path.expanduser(config["python"]))
    root = Path.home() / ".cache" / "hierdiscover-vulcan"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if root.stat().st_uid != os.getuid() or root.stat().st_mode & 0o077:
        raise RuntimeError(f"Vulcan bootstrap directory must be private (0700): {root}")
    with tempfile.TemporaryDirectory(prefix="session-", dir=root) as temporary:
        directory = Path(temporary)
        for name, source in (("worker.py", config["worker_source"]), ("sandbox.py", config["sandbox_source"])):
            descriptor = os.open(directory / name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(descriptor, "w") as output:
                output.write(source)
        Broker(config, jobs, directory).run()


if __name__ == "__main__":
    def interrupted(_signum, _frame):
        raise SystemExit(1)

    signal.signal(signal.SIGHUP, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        if len(sys.argv) > 1 and sys.argv[1] == "worker":
            worker(sys.argv[2])
        else:
            broker()
    except Exception as error:
        print(json.dumps({"event": "error", "error": str(error)}), flush=True)
        sys.exit(1)
