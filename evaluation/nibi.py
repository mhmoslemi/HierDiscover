"""Slurm evaluation client: one bounded transfer loop, durable task identities."""

from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import fcntl
import json
import math
import os
from pathlib import Path
import re
import selectors
import shlex
import subprocess
import threading
import time
import uuid

from evaluation.nibi_worker import InfrastructureError, canonical, digest, publish, read, task_id
from evaluation.nibi_exchange import BATCH_BYTES, BATCH_COUNT


DEFAULT_JOBS = "29403095,29403362,29404936,29407145,29409056,29409057,29409241"
CONFIG_KEYS = ("problem", "problem_type", "num_circles", "advantage_mode", "fail_score", "eval_cpus", "budget_s",
               "sandbox_timeout_s", "ac1_ttt_rollouts", "erdos_reward_anchors", "seed")


def source_bundle(backend="nibi"):
    root = Path(__file__).resolve().parents[1]
    paths = [root / path for path in (
        "config_validation.py", "evaluation/__init__.py", "evaluation/nibi_worker.py",
        "evaluation/sandbox.py", "evaluation/reward.py", "evaluation/execution.py", "problems/__init__.py",
        "problems/registry.py", "problems/base.py", "problems/ac_inequalities.py",
        "problems/erdos.py", "problems/circle_packing.py",
        "generation/__init__.py", "generation/output_validation.py",
        "examples/ac_inequalities/seeds.py")]
    if backend == "vulcan":
        paths.append(root / "evaluation/vulcan_worker.py")
    paths.extend((root / "prompts").rglob("*.py"))
    return {str(path.relative_to(root)): path.read_text() for path in sorted(paths)}


class SSHTransport:
    timeout = 120

    def __init__(self, cfg, run_id, files):
        self.label = getattr(cfg, "evaluation_backend", "nibi")
        self.host = cfg.nibi_host
        self.python = cfg.nibi_python
        root = cfg.nibi_root.rstrip("/")
        if not root.startswith("/") or self.host.startswith("-"):
            raise ValueError("Nibi root must be absolute and host must be an SSH hostname/alias")
        self.bundle = f"{root}/code/{digest(files)}"
        self.root = f"{root}/runs/{run_id}"
        self.files = files
        self.pinned_deployment = None
        self.process = None
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.buffer = bytearray()
        self.stderr = bytearray()
        self.phase = "SSH/remote startup"

    def _ssh(self, command):
        return ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=10",
                "-oServerAliveInterval=15", "-oServerAliveCountMax=3", self.host, command]

    def _call(self, command, payload):
        result = subprocess.run(
            self._ssh(command), input=canonical(payload), text=True,
            capture_output=True, timeout=self.timeout)
        if result.returncode:
            raise OSError(f"Nibi SSH exited {result.returncode}: {result.stderr[-1200:]}")
        try:
            value = json.loads(result.stdout)
        except ValueError as error:
            raise OSError("Incomplete Nibi reply; retrying transfer only") from error
        if value.get("error"):
            raise InfrastructureError(value["error"])
        return value

    def pin_deployment(self, deployment):
        if not re.fullmatch(r"[0-9a-f]{64}", deployment):
            raise InfrastructureError("Invalid saved evaluation deployment hash")
        self.bundle = str(Path(self.bundle).with_name(deployment))
        self.pinned_deployment = deployment

    def bootstrap(self):
        if self.pinned_deployment is not None:
            script = (
                "import json,sys,pathlib,hashlib; p=json.load(sys.stdin); "
                "target=pathlib.Path(p['target']); "
                "files={str(f.relative_to(target)):f.read_text() for f in target.rglob('*.py')}; "
                "actual=hashlib.sha256(json.dumps(files,sort_keys=True,separators=(',',':')).encode()).hexdigest(); "
                "print(json.dumps({} if actual==p['deployment'] else "
                "{'error':'Saved evaluator bundle is missing or changed: '+str(target)"
                "+'; restore the original bundle before resuming'}))"
            )
            self._call(shlex.join([self.python, "-c", script]), {
                "target": self.bundle, "deployment": self.pinned_deployment})
            return
        script = (
            "import json,sys,pathlib,os,tempfile,shutil; "
            "p=json.load(sys.stdin); target=pathlib.Path(p['target']); "
            "target.parent.mkdir(parents=True,exist_ok=True); "
            "exec(\"if not target.exists():\\n"
            " tmp=pathlib.Path(tempfile.mkdtemp(dir=target.parent))\\n"
            " for k,v in p['files'].items():\\n"
            "  (tmp/k).parent.mkdir(parents=True,exist_ok=True)\\n"
            "  (tmp/k).write_text(v)\\n"
            " try: os.rename(tmp,target)\\n"
            " except OSError: shutil.rmtree(tmp)\\n\"); "
            "assert all((target/k).read_text()==v for k,v in p['files'].items()); "
            "print('{}')"
        )
        self._call(shlex.join([self.python, "-c", script]), {"target": self.bundle, "files": self.files})

    def rpc(self, payload):
        with self.lock:
            started = time.monotonic()
            try:
                if self.closed.is_set():
                    raise OSError("Nibi transport closed")
                if self.process is None:
                    # Load the new transfer handler against the original, immutable worker bundle.
                    script = Path(__file__).with_name("nibi_exchange.py").read_text()
                    command = (f"cd {shlex.quote(self.bundle)} && exec "
                               + shlex.join([self.python, "-u", "-c", script, self.root, self.label]))
                    self.phase = "SSH/remote startup"
                    self.process = subprocess.Popen(self._ssh(command), stdin=subprocess.PIPE,
                                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
                    for pipe in (self.process.stdin, self.process.stdout, self.process.stderr):
                        os.set_blocking(pipe.fileno(), False)
                    self._exchange(ready=True)
                connected = time.monotonic()
                self.phase = "request upload"
                value = self._exchange((canonical(payload) + "\n").encode())
                if value.get("transport_error"):
                    raise OSError(value["transport_error"])
                if value.get("error"):
                    raise InfrastructureError(value["error"])
                elapsed = time.monotonic() - started
                if elapsed >= 10:
                    timings = ", ".join(f"{key}={seconds:.1f}s" for key, seconds in value.get("timings", {}).items())
                    print(f"[{self.label}] slow exchange: total={elapsed:.1f}s, setup={connected - started:.1f}s"
                          + (f", remote {timings}" if timings else ""), flush=True)
                return value
            except BaseException:
                self._disconnect()
                raise

    def _exchange(self, data=b"", *, ready=False):
        pending = memoryview(data)
        deadline = time.monotonic() + self.timeout
        with selectors.DefaultSelector() as selector:
            selector.register(self.process.stdout, selectors.EVENT_READ, "stdout")
            selector.register(self.process.stderr, selectors.EVENT_READ, "stderr")
            if pending:
                selector.register(self.process.stdin, selectors.EVENT_WRITE, "stdin")
            while True:
                if self.closed.is_set():
                    raise OSError("Nibi transport closed")
                while b"\n" in self.buffer:
                    line, _, rest = self.buffer.partition(b"\n")
                    self.buffer = bytearray(rest)
                    try:
                        frame = json.loads(line)
                    except ValueError as error:
                        raise OSError("Invalid Nibi transfer frame") from error
                    if "phase" in frame:
                        self.phase = frame["phase"]
                        if ready and self.phase == "ready":
                            return
                    elif "reply" in frame and not ready and not pending:
                        return frame["reply"]
                    else:
                        raise OSError("Unexpected Nibi transfer frame")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise OSError(f"Nibi transfer made no progress for {self.timeout}s during {self.phase}; "
                                  f"{self.stderr.decode(errors='replace')}")
                for key, _ in selector.select(min(remaining, 1)):
                    try:
                        if key.data == "stdin":
                            written = os.write(key.fd, pending[:65536])
                            pending = pending[written:]
                            if not pending:
                                selector.unregister(key.fileobj)
                                self.phase = "waiting for remote handler"
                            deadline = time.monotonic() + self.timeout
                            continue
                        chunk = os.read(key.fd, 65536)
                    except BlockingIOError:
                        continue
                    if not chunk:
                        selector.unregister(key.fileobj)
                        if key.data == "stdout":
                            try:
                                self.stderr = (self.stderr + os.read(self.process.stderr.fileno(), 65536))[-1200:]
                            except BlockingIOError:
                                pass
                            raise OSError(f"Nibi exchange closed during {self.phase}; "
                                          f"{self.stderr.decode(errors='replace')}")
                        continue
                    if key.data == "stdout":
                        self.buffer.extend(chunk)
                        deadline = time.monotonic() + self.timeout
                    else:
                        self.stderr = (self.stderr + chunk)[-1200:]

    def _disconnect(self):
        process, self.process = self.process, None
        self.buffer.clear()
        self.stderr.clear()
        if process is not None:
            if process.poll() is None:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            for pipe in (process.stdin, process.stdout, process.stderr):
                pipe.close()

    def close(self):
        self.closed.set()
        with self.lock:
            self._disconnect()


class NibiEvaluator:
    def __init__(self, cfg, run_dir, *, transport_factory=SSHTransport, directory_name="nibi_eval",
                 resume_step=None):
        self.label = getattr(cfg, "evaluation_backend", "nibi")
        if cfg.problem not in {"ac1", "ac2", "erdos", "circle_packing"}:
            raise ValueError("Remote evaluation supports AC1, AC2, Erdős, and circle packing")
        if not math.isfinite(cfg.sandbox_timeout_s) or cfg.sandbox_timeout_s <= 0:
            raise ValueError("Nibi requires a positive finite sandbox timeout")
        self.directory = Path(run_dir) / directory_name
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock_file = (self.directory / "controller.lock").open("a")
        try:
            fcntl.flock(self.lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            self.lock_file.close()
            raise InfrastructureError("Another controller owns this Nibi run") from error
        self.condition = threading.Condition()
        self.pending = {}
        self.requests = {}
        self.acknowledged = set()
        self.accepted = set()
        self.remote_states = {}
        self.verifying = set()
        self.verification_pool = None
        self.inspect_before_upload = set()
        self.error = None
        self.stop = threading.Event()
        self.wake = threading.Event()
        self.thread = None
        self.remote_started = False
        self.outage_s = float(cfg.nibi_outage_s)
        self.poll_s = 10
        files = source_bundle(self.label)
        config = {key: getattr(cfg, key) for key in CONFIG_KEYS if hasattr(cfg, key)}
        config.update(eval_memory_mb=int(cfg.nibi_memory_mb))
        # JSON normalization makes saved tuple/list values identical after a restart.
        self.config = json.loads(canonical(config))
        self.contract = {"protocol": "execution-v1", "deployment": digest(files), "config": self.config,
                         "jobs": cfg.nibi_jobs.split(",")}
        try:
            from evaluation.resume import at_checkpoint, require_checkpoint, restart_pool, task_step

            boundary = at_checkpoint(run_dir, resume_step)
            path = self.directory / "identity.json"
            identity = read(path) if path.exists() else {"run_id": uuid.uuid4().hex}
            if "contract" in identity:
                saved_contract = identity["contract"]
                legacy = "protocol" not in saved_contract
                saved_config = dict(saved_contract["config"])
                if legacy:
                    saved_config.pop("verification_timeout_s", None)
                requested_config = dict(self.config)
                # Older single-cluster contracts predate the explicit problem key.
                run_config_path = Path(run_dir) / "config.json"
                if ("problem" not in saved_contract["config"] and run_config_path.is_file()
                        and read(run_config_path).get("problem") == cfg.problem):
                    requested_config.pop("problem", None)
                differences = [
                    f"{key}: saved={saved_config.get(key)!r}, requested={requested_config.get(key)!r}"
                    for key in sorted(saved_config.keys() | requested_config.keys())
                    if saved_config.get(key) != requested_config.get(key)
                    or (key in saved_config) != (key in requested_config)
                ]
                if saved_contract["jobs"] != self.contract["jobs"]:
                    require_checkpoint(run_dir, resume_step)
                endpoint = [cfg.nibi_host, cfg.nibi_python, cfg.nibi_root]
                if identity["endpoint"] != endpoint:
                    differences.append(f"endpoint: saved={identity['endpoint']!r}, requested={endpoint!r}")
                if differences:
                    raise InfrastructureError(
                        "Cannot change pinned evaluation settings on resume; restore the saved values: "
                        + "; ".join(differences))
                if boundary:
                    identity = restart_pool(self, cfg, files, identity, transport_factory, resume_step)
                elif legacy:
                    from evaluation.upgrade import upgrade_legacy
                    identity = upgrade_legacy(self, cfg, files, identity, transport_factory)
                elif saved_contract != self.contract:
                    raise InfrastructureError(
                        "Evaluator source changed since this execution-only run started; "
                        "restore its source revision before resuming")
            identity.update(contract=self.contract, endpoint=[cfg.nibi_host, cfg.nibi_python, cfg.nibi_root])
            publish(path, identity, immutable=True)
            self.first_step = int(identity.get("first_step", 0))
            if not hasattr(self, "transport"):
                self.transport = transport_factory(cfg, identity["run_id"], files)
            has_spool = False
            for path in (self.directory / "requests").glob("*.json"):
                if task_step(path.stem) < self.first_step:
                    continue
                has_spool = True
                if ((self.directory / "results" / path.name).exists()
                        or (self.directory / "executions" / path.name).exists()):
                    self.accepted.add(path.stem)
                else:
                    request = read(path)
                    self.requests[request["id"]] = request
                    self.inspect_before_upload.add(request["id"])
            self._startup_retry(self.transport.bootstrap)
            self.remote_started = True
            self._startup_retry(lambda: self._release_abandoned_startups(Path(run_dir), cfg))
            upgrade_start = ((self.directory / "execution_upgrade.json").exists()
                             and not (self.directory / "upgrade_started.json").exists())
            for _ in range(60):
                reply = self._startup_retry(lambda: self.transport.rpc({
                    "action": "start", "contract": self.contract, "recover": has_spool and not upgrade_start}))
                self.allocations = reply["allocations"]
                if reply["states"] and all(state in {"ready", "retained"} for state in reply["states"]):
                    break
                time.sleep(2)
            else:
                raise InfrastructureError("Nibi workers did not become ready after 60 startup checks; inspect the remote srun logs")
            if upgrade_start:
                publish(self.directory / "upgrade_started.json", {}, immutable=True)
            from problems.registry import get_problem
            local_config = dict(vars(cfg))
            local_config.pop("verification_timeout_s", None)
            local_config.pop("eval_memory_mb", None)
            self.local_problem = get_problem(cfg.problem, local_config)
            cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
            self.verification_pool = ThreadPoolExecutor(
                max_workers=max(1, cpus // max(1, cfg.eval_cpus)),
                thread_name_prefix=f"{self.label}-local-verification")
            self.capacity = sum(row["slots"] for row in self.allocations)
            label = "resuming retained pools" if "retained" in reply["states"] else "ready"
            print(f"[{self.label}] {label}: " + ", ".join(f"{row['job']}={row['slots']} slots" for row in self.allocations)
                  + f"; {self.capacity} total", flush=True)
            print(f"[{self.label}] sandbox execution remote; verification/scoring local, "
                  "without a separate verification timeout", flush=True)
            self.thread = threading.Thread(target=self._run, name="nibi-transfer", daemon=True)
            self.thread.start()
        except BaseException:
            try:
                self._stop_idle_workers()
            finally:
                try:
                    close = getattr(getattr(self, "transport", None), "close", None)
                    if close is not None:
                        close()
                finally:
                    if self.verification_pool is not None:
                        self.verification_pool.shutdown(wait=True, cancel_futures=True)
                    self.lock_file.close()
            raise

    def _startup_retry(self, operation):
        delay = 5
        while True:
            try:
                return operation()
            except (OSError, subprocess.TimeoutExpired) as error:
                print(f"[{self.label}] startup transfer unavailable; retrying in {delay}s: {error}", flush=True)
                if self.stop.wait(delay):
                    raise
                delay = min(delay * 2, 60)

    def _release_abandoned_startups(self, run_dir, cfg):
        endpoint = [cfg.nibi_host, cfg.nibi_python, cfg.nibi_root]
        with ExitStack() as locks:
            previous = []
            paths = [path for name in ("nibi_eval", "vulcan_eval")
                     for path in run_dir.parent.glob(f"*/{name}/identity.json")]
            for path in sorted(paths):
                directory = path.parent
                if directory.resolve() == self.directory.resolve() or (directory / "workers_stop_requested.json").exists():
                    continue
                identity = read(path)
                if (identity["endpoint"] != endpoint
                        or not set(identity["contract"]["jobs"]).intersection(self.contract["jobs"])):
                    continue
                handle = locks.enter_context((directory / "controller.lock").open("a"))
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    handle.close()
                    continue
                if next((directory / "requests").glob("*.json"), None) is not None:
                    handle.close()
                    continue
                previous.append((directory, identity))
            if not previous:
                return
            reply = self.transport.rpc({"action": "retire_idle", "runs": [
                {"run_id": identity["run_id"], "contract": identity["contract"]}
                for _, identity in previous]})
            for directory, identity in previous:
                if not reply[identity["run_id"]]["stop_requested"]:
                    raise InfrastructureError(f"Remote work exists for {directory.parent}; retained it instead of releasing its pool")
                publish(directory / "workers_stop_requested.json", {})
                print(f"[{self.label}] releasing unused workers from interrupted startup: {directory.parent}", flush=True)

    def _stop_idle_workers(self):
        if (not self.remote_started or (self.directory / "workers_stop_requested.json").exists()
                or (self.directory.parent / "training_state.pt").exists()
                or next(self.directory.parent.glob("step*/step*.parents.json"), None) is not None
                or next((self.directory / "requests").glob("*.json"), None) is not None):
            return
        try:
            reply = self.transport.rpc({"action": "stop_idle", "contract": self.contract})
            if reply["stop_requested"]:
                publish(self.directory / "workers_stop_requested.json", {})
        except Exception as error:
            print(f"[{self.label}] idle pool cleanup deferred to the next launch: {error}", flush=True)

    def _allocation(self):
        outstanding = {row["job"]: 0 for row in self.allocations}
        totals = dict(outstanding)
        for identity, request in self.requests.items():
            totals[request["allocation"]] += 1
            if identity not in self.accepted:
                outstanding[request["allocation"]] += 1
        return min(self.allocations, key=lambda row: (
            outstanding[row["job"]] / row["slots"], totals[row["job"]] / row["slots"], row["job"]))["job"]

    def submit(self, identity, text, parent, final_answer_text=None):
        from evaluation.resume import task_step

        if task_step(identity) < self.first_step:
            raise InfrastructureError(f"Task {identity} predates this pool's checkpoint; refusing re-execution")
        payload = {"response": text, "parent": asdict(parent), "final_answer": final_answer_text,
                   "config": self.config, "deployment": self.contract["deployment"]}
        payload = json.loads(canonical(payload))
        with self.condition:
            if self.error or self.stop.is_set():
                raise InfrastructureError(str(self.error or "Nibi controller is closed"))
            request = self.requests.get(identity)
            path = self.directory / "requests" / f"{identity}.json"
            if request is None and path.exists():
                request = read(path)
                self.requests[identity] = request
            if request is None:
                allocation = self._allocation()
                slots = next(row["slots"] for row in self.allocations if row["job"] == allocation)
                ahead = sum(row["allocation"] == allocation and key not in self.accepted
                            for key, row in self.requests.items())
                max_duration = self.config["sandbox_timeout_s"] + 60
                request = {"id": identity, "digest": digest(payload), "payload": payload,
                           "allocation": allocation, "created": time.time(),
                           "queue_timeout_s": (math.ceil((ahead + 1) / slots) + 1) * max_duration + 300}
                publish(path, request, immutable=True)
                self.requests[identity] = request
            elif request["digest"] != digest(payload):
                raise InfrastructureError(f"Saved Nibi task inputs changed: {identity}; use the original configuration or a new run")
            if identity in self.pending:
                return self.pending[identity]
            future = Future()
            self.pending[identity] = future
            path = self.directory / "results" / f"{identity}.json"
            if path.exists():
                future.set_result(self._reward(request, read(path)))
            else:
                execution_path = self.directory / "executions" / f"{identity}.json"
                if execution_path.exists():
                    self._queue_verification(request, read(execution_path))
            if sum(key not in self.acknowledged and not value.done()
                   for key, value in self.pending.items()) >= BATCH_COUNT:
                self.wake.set()
            return future

    @staticmethod
    def _check_identity(request, result):
        if result.get("id") != request["id"] or result.get("digest") != request["digest"]:
            raise InfrastructureError(f"Nibi result identity mismatch: {request['id']}")
        if result.get("error"):
            raise InfrastructureError(f"Nibi task {request['id']}: {result['error']}; task was not requeued")

    @staticmethod
    def _reward(request, result):
        from problems.base import RewardResult

        NibiEvaluator._check_identity(request, result)
        value = RewardResult(**result["reward"])
        if (not math.isfinite(value.reward) or value.failure_kind == "infrastructure"
                or (value.valid and (not value.parsed or not value.ran
                    or value.raw_score is None or not math.isfinite(value.raw_score)
                    or not value.construction))):
            raise InfrastructureError(f"Invalid Nibi result: {request['id']}")
        return value

    def _queue_verification(self, request, result):
        self._check_identity(request, result)
        identity = request["id"]
        if "execution" not in result:
            raise InfrastructureError(f"Worker returned a reward instead of sandbox output: {identity}")
        publish(self.directory / "executions" / f"{identity}.json", result, immutable=True)
        with self.condition:
            self.accepted.add(identity)
            if identity in self.verifying or identity not in self.pending:
                return
            self.verifying.add(identity)

        def verify():
            from evaluation.execution import decode_output, score_remote_execution
            from problems.base import RewardResult

            saved = read(self.directory / "executions" / f"{identity}.json")
            self._check_identity(request, saved)
            execution = saved["execution"]
            reward = score_remote_execution(
                self.local_problem,
                RewardResult(**execution["result"]), decode_output(execution["output"]))
            if reward.raw_score is not None:
                reward.raw_score = float(reward.raw_score)
            if reward.construction is not None:
                reward.construction = [float(value) for value in reward.construction]
            scored = {"id": identity, "digest": request["digest"],
                      "worker": saved.get("worker"), "reward": asdict(reward)}
            self._reward(request, scored)
            publish(self.directory / "results" / f"{identity}.json", scored, immutable=True)
            return reward

        def completed(scoring):
            try:
                reward = scoring.result()
            except Exception as error:
                if not self.stop.is_set():
                    self._fail(InfrastructureError(f"Local verification failed for {identity}: {error}"))
            else:
                with self.condition:
                    future = self.pending.get(identity)
                    if future is not None and not future.done():
                        future.set_result(reward)
            finally:
                with self.condition:
                    self.verifying.discard(identity)
                self.wake.set()

        self.verification_pool.submit(verify).add_done_callback(completed)

    def _synchronize(self):
        with self.condition:
            outstanding = [identity for identity, future in self.pending.items()
                           if not future.done() and identity not in self.accepted]
            uploads, upload_bytes = [], 0
            for identity in outstanding:
                if identity in self.acknowledged or identity in self.inspect_before_upload:
                    continue
                size = len(canonical(self.requests[identity]).encode())
                if uploads and (len(uploads) >= BATCH_COUNT or upload_bytes + size > BATCH_BYTES):
                    break
                uploads.append(identity)
                upload_bytes += size
            wanted = outstanding
            requests = [self.requests[identity] for identity in uploads]
            snapshot = {identity: self.requests[identity] for identity in wanted}
        if not wanted:
            self._report_progress()
            return None
        try:
            reply = self.transport.rpc({"action": "sync", "requests": requests, "wanted": wanted})
        except (OSError, subprocess.TimeoutExpired):
            # The upload may have succeeded even when its reply did not arrive.
            with self.condition:
                self.inspect_before_upload.update(uploads)
            raise
        if set(reply["states"]) != set(wanted):
            raise InfrastructureError("Nibi reply omitted requested task states")
        result_error = None
        for result in reply["results"]:
            identity = result["id"]
            if identity not in wanted:
                raise InfrastructureError("Nibi returned an unrequested result")
            try:
                self._queue_verification(snapshot[identity], result)
            except InfrastructureError as error:
                result_error = error
                continue
        if result_error is not None:
            raise result_error
        for identity, state in reply["states"].items():
            if state not in {"missing", "queued", "running", "done"}:
                raise InfrastructureError(f"Invalid Nibi task state: {identity}: {state}")
            self.inspect_before_upload.discard(identity)
            if state == "missing":
                if identity in self.acknowledged or identity in uploads:
                    raise InfrastructureError(f"Nibi lost durable task {identity}; refusing automatic re-execution")
                continue
            self.acknowledged.add(identity)
            request = snapshot[identity]
            queued_for = reply.get("queued_for", {}).get(identity, time.time() - request["created"])
            if state == "queued" and queued_for > request["queue_timeout_s"]:
                raise InfrastructureError(f"Nibi task {identity} remained queued too long; resume after inspecting its allocation")
        if reply.get("fatal"):
            raise InfrastructureError(reply["fatal"])
        warning = reply.get("warning")
        if warning and warning != getattr(self, "health_warning", None):
            print(f"[{self.label}] {warning}; retaining tasks while waiting for results", flush=True)
        self.health_warning = warning
        with self.condition:
            self.remote_states.update({key: "upload" if state == "missing" else state
                                       for key, state in reply["states"].items()})
            more_uploads = any(identity not in self.accepted and identity not in self.acknowledged and not future.done()
                               for identity, future in self.pending.items())
        self._report_progress()
        return more_uploads or reply.get("more_results", False)

    def _report_progress(self):
        with self.condition:
            active = [self.remote_states.get(identity, "upload")
                      for identity, future in self.pending.items()
                      if not future.done() and identity not in self.accepted]
            verifying = len(self.verifying)
        if not active and not verifying:
            return
        if time.monotonic() - getattr(self, "last_progress", 0) >= 30:
            print(f"[{self.label}] last observed: {active.count('upload')} awaiting transfer, "
                  f"{active.count('queued')} queued, {active.count('running')} running; "
                  f"{verifying} awaiting/completing local verification; "
                  f"{len(self.accepted)} results received in this run", flush=True)
            self.last_progress = time.monotonic()

    def _run(self):
        disconnected = None
        retry_delay = min(self.poll_s, 5)
        last_warning = 0
        while not self.stop.is_set():
            self.wake.clear()
            try:
                more = self._synchronize()
                if more is None:
                    self.wake.wait(self.poll_s)
                    continue
                if disconnected is not None:
                    print(f"[{self.label}] transfers resumed; collecting existing tasks", flush=True)
                disconnected = None
                retry_delay = min(self.poll_s, 5)
            except (OSError, subprocess.TimeoutExpired) as error:
                now = time.monotonic()
                if disconnected is None:
                    disconnected = now
                    last_warning = now
                    print(f"[{self.label}] transfer interrupted; remote work retained; retrying: {error}", flush=True)
                elif now - last_warning >= self.outage_s:
                    print(f"[{self.label}] no successful transfer for {now - disconnected:.0f}s; "
                          f"still retrying, evaluations retained: {error}", flush=True)
                    last_warning = now
                self.stop.wait(retry_delay)
                retry_delay = min(retry_delay * 2, 60)
                continue
            except Exception as error:
                self._fail(error)
                return
            self.wake.wait(0 if more else self.poll_s)

    def _fail(self, error):
        with self.condition:
            self.error = error
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(error)

    def close(self):
        self.stop.set()
        self.wake.set()
        try:
            self._fail(InfrastructureError("Nibi controller stopped; durable remote tasks were retained"))
            self._stop_idle_workers()
        finally:
            try:
                close = getattr(self.transport, "close", None)
                if close is not None:
                    close()
                if self.thread is not None:
                    self.thread.join(timeout=3)
                if self.verification_pool is not None:
                    self.verification_pool.shutdown(wait=True, cancel_futures=True)
            finally:
                self.lock_file.close()

    def finish(self):
        try:
            self.transport.rpc({"action": "stop"})
        except (OSError, subprocess.TimeoutExpired) as error:
            print(f"[{self.label}] could not release idle worker steps: {error}; workers remain in their allocations", flush=True)

    def release(self, futures):
        with self.condition:
            for identity in list(self.pending):
                if self.pending[identity] in futures:
                    self.pending.pop(identity).cancel()
                    self.remote_states.pop(identity, None)
                    if identity in self.accepted:
                        self.requests.pop(identity, None)
                        self.acknowledged.discard(identity)
                        self.inspect_before_upload.discard(identity)


class NibiStepPool:
    def __init__(self, evaluator):
        self.evaluator = evaluator
        self.futures = []

    def submit(self, identity, text, parent, final_answer_text=None):
        future = self.evaluator.submit(identity, text, parent, final_answer_text)
        self.futures.append(future)
        return future

    def shutdown(self, wait=True):
        # Stop local callbacks before the step closes its artifact writer.
        self.evaluator.release(set(self.futures))


def partial_rollouts(run_dir, step, cfg):
    from experiment_io import load_rollout_token_ids

    directory = Path(run_dir) / f"step{step:02d}"
    if not (directory / f"step{step:02d}.parents.json").exists():
        return None
    rows, counts = [], [0] * cfg.groups_per_step
    paths = list(directory.glob(f"step{step:02d}_group*_rollout*.meta.json"))
    for path in paths:
        meta = read(path)
        rows.append({"meta": meta, "path": path})
    rows.sort(key=lambda row: (row["meta"]["group"], row["meta"]["rollout"]))
    for row in rows:
        meta, path = row["meta"], row["path"]
        group, index = meta["group"], meta["rollout"]
        if (meta["step"] != step or not 0 <= group < len(counts)
                or meta["parent_group"] != group or index != counts[group] or index >= cfg.group_size):
            raise InfrastructureError(f"Invalid saved Nibi rollout coordinates: {path}")
        base = directory / f"step{step:02d}_group{group:02d}_rollout{index:03d}"
        if path != base.with_suffix(".meta.json"):
            raise InfrastructureError(f"Saved Nibi rollout filename mismatch: {path}")
        for suffix in (".txt", ".prompt.txt", ".tokens.zlib"):
            if not base.with_suffix(suffix).is_file():
                raise InfrastructureError(f"Missing committed Nibi rollout artifact: {base}{suffix}")
        if len(load_rollout_token_ids(base.with_suffix(".tokens.zlib"))) != meta["n_response_tokens"]:
            raise InfrastructureError(f"Saved Nibi rollout tokens changed: {path}")
        counts[group] += 1
    return rows
