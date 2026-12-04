"""Nibi-only AC1 evaluation: one bounded transfer loop, durable task identities."""

from concurrent.futures import Future
from contextlib import ExitStack
from dataclasses import asdict
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import threading
import time
import uuid

from evaluation.nibi_worker import InfrastructureError, canonical, digest, publish, read, task_id


DEFAULT_JOBS = "29403095,29403362,29404936,29407145,29409056,29409057,29409241"
CONFIG_KEYS = ("problem_type", "advantage_mode", "fail_score", "eval_cpus", "budget_s",
               "sandbox_timeout_s", "ac1_ttt_rollouts", "erdos_reward_anchors", "seed")


def source_bundle():
    root = Path(__file__).resolve().parents[1]
    paths = [root / path for path in (
        "config_validation.py", "evaluation/__init__.py", "evaluation/nibi_worker.py",
        "evaluation/sandbox.py", "evaluation/reward.py", "problems/__init__.py",
        "problems/registry.py", "problems/base.py", "problems/ac_inequalities.py",
        "generation/__init__.py", "generation/output_validation.py",
        "examples/ac_inequalities/seeds.py")]
    paths.extend((root / "prompts").rglob("*.py"))
    return {str(path.relative_to(root)): path.read_text() for path in sorted(paths)}


class SSHTransport:
    timeout = 30

    def __init__(self, cfg, run_id, files):
        self.host = cfg.nibi_host
        self.python = cfg.nibi_python
        root = cfg.nibi_root.rstrip("/")
        if not root.startswith("/") or self.host.startswith("-"):
            raise ValueError("Nibi root must be absolute and host must be an SSH hostname/alias")
        self.bundle = f"{root}/code/{digest(files)}"
        self.root = f"{root}/runs/{run_id}"
        self.files = files

    def _call(self, command, payload):
        result = subprocess.run(
            ["ssh", "-T", "-oBatchMode=yes", "-oConnectTimeout=10",
             "-oServerAliveInterval=5", "-oServerAliveCountMax=2", self.host,
             command], input=canonical(payload), text=True, capture_output=True, timeout=self.timeout)
        if result.returncode:
            raise OSError(f"Nibi SSH exited {result.returncode}: {result.stderr[-1200:]}")
        try:
            value = json.loads(result.stdout)
        except ValueError as error:
            raise OSError("Incomplete Nibi reply; retrying transfer only") from error
        if value.get("error"):
            raise InfrastructureError(value["error"])
        return value

    def bootstrap(self):
        script = (
            "import json,sys,pathlib,os,tempfile,shutil; "
            "p=json.load(sys.stdin); target=pathlib.Path(p['target']); "
            "target.parent.mkdir(parents=True,exist_ok=True); "
            "tmp=pathlib.Path(tempfile.mkdtemp(dir=target.parent)); "
            "[( (tmp/k).parent.mkdir(parents=True,exist_ok=True), (tmp/k).write_text(v)) "
            "for k,v in p['files'].items()]; "
            "exec(\"try:\\n os.rename(tmp,target)\\nexcept OSError:\\n shutil.rmtree(tmp)\\n\"); "
            "assert all((target/k).read_text()==v for k,v in p['files'].items()); "
            "print('{}')"
        )
        self._call(shlex.join([self.python, "-c", script]), {"target": self.bundle, "files": self.files})

    def rpc(self, payload):
        command = (f"cd {shlex.quote(self.bundle)} && "
                   + shlex.join([self.python, "-m", "evaluation.nibi_worker", "rpc", self.root]))
        return self._call(command, payload)


class NibiEvaluator:
    def __init__(self, cfg, run_dir, *, transport_factory=SSHTransport):
        if cfg.problem != "ac1" or cfg.problem_type != "ac1" or cfg.advantage_mode != "hinge":
            raise ValueError("Nibi evaluation currently requires AC1 with hinge advantage")
        if not math.isfinite(cfg.sandbox_timeout_s) or cfg.sandbox_timeout_s <= 0:
            raise ValueError("Nibi requires a positive finite sandbox timeout")
        self.directory = Path(run_dir) / "nibi_eval"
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
        self.poll_cursor = 0
        self.error = None
        self.stop = threading.Event()
        self.thread = None
        self.remote_started = False
        self.outage_s = float(cfg.nibi_outage_s)
        self.poll_s = 3
        files = source_bundle()
        config = {key: getattr(cfg, key) for key in CONFIG_KEYS if hasattr(cfg, key)}
        config.update(verification_timeout_s=120, eval_memory_mb=int(cfg.nibi_memory_mb))
        # JSON normalization makes saved tuple/list values identical after a restart.
        self.config = json.loads(canonical(config))
        self.contract = {"deployment": digest(files), "config": self.config,
                         "jobs": cfg.nibi_jobs.split(",")}
        try:
            path = self.directory / "identity.json"
            identity = read(path) if path.exists() else {"run_id": uuid.uuid4().hex}
            publish(path, {"run_id": identity["run_id"], "contract": self.contract,
                           "endpoint": [cfg.nibi_host, cfg.nibi_python, cfg.nibi_root]}, immutable=True)
            self.transport = transport_factory(cfg, identity["run_id"], files)
            has_spool = False
            for path in (self.directory / "requests").glob("*.json"):
                has_spool = True
                if (self.directory / "results" / path.name).exists():
                    self.accepted.add(path.stem)
                else:
                    request = read(path)
                    self.requests[request["id"]] = request
            self.transport.bootstrap()
            self.remote_started = True
            self._release_abandoned_startups(Path(run_dir), cfg)
            started = time.monotonic()
            while True:
                reply = self.transport.rpc({"action": "start", "contract": self.contract,
                                            "recover": has_spool})
                self.allocations = reply["allocations"]
                if reply["states"] and all(state in {"ready", "retained"} for state in reply["states"]):
                    break
                if time.monotonic() - started > 120:
                    raise InfrastructureError("Nibi workers did not become ready within 120s; inspect the remote srun logs")
                time.sleep(2)
            self.capacity = sum(row["slots"] for row in self.allocations)
            label = "resuming retained pools" if "retained" in reply["states"] else "ready"
            print(f"[nibi] {label}: " + ", ".join(f"{row['job']}={row['slots']} slots" for row in self.allocations)
                  + f"; {self.capacity} total; all candidate evaluation stays on Nibi", flush=True)
            self.thread = threading.Thread(target=self._run, name="nibi-transfer", daemon=True)
            self.thread.start()
        except BaseException:
            try:
                self._stop_idle_workers()
            finally:
                self.lock_file.close()
            raise

    def _release_abandoned_startups(self, run_dir, cfg):
        endpoint = [cfg.nibi_host, cfg.nibi_python, cfg.nibi_root]
        with ExitStack() as locks:
            previous = []
            for path in sorted(run_dir.parent.glob("*/nibi_eval/identity.json")):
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
                print(f"[nibi] releasing unused workers from interrupted startup: {directory.parent}", flush=True)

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
            print(f"[nibi] idle pool cleanup deferred to the next launch: {error}", flush=True)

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
        task_id(identity)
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
                max_duration = self.config["sandbox_timeout_s"] + self.config["verification_timeout_s"] + 60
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
            self.condition.notify_all()
            return future

    @staticmethod
    def _reward(request, result):
        from problems.base import RewardResult

        if result.get("id") != request["id"] or result.get("digest") != request["digest"]:
            raise InfrastructureError(f"Nibi result identity mismatch: {request['id']}")
        if result.get("error"):
            raise InfrastructureError(f"Nibi task {request['id']}: {result['error']}; task was not requeued")
        value = RewardResult(**result["reward"])
        if (not math.isfinite(value.reward) or value.failure_kind == "infrastructure"
                or (value.valid and (not value.parsed or not value.ran
                    or value.raw_score is None or not math.isfinite(value.raw_score)
                    or not value.construction))):
            raise InfrastructureError(f"Invalid Nibi result: {request['id']}")
        return value

    def _synchronize(self):
        with self.condition:
            outstanding = [identity for identity, future in self.pending.items() if not future.done()]
            uploads = [identity for identity in outstanding if identity not in self.acknowledged][:8]
            polling = [identity for identity in outstanding if identity in self.acknowledged]
            start = self.poll_cursor % max(1, len(polling))
            wanted = uploads + (polling[start:] + polling[:start])[:8]
            self.poll_cursor = start + 8
            requests = [self.requests[identity] for identity in uploads]
            snapshot = {identity: self.requests[identity] for identity in wanted}
        if not wanted:
            return
        reply = self.transport.rpc({"action": "sync", "requests": requests, "wanted": wanted})
        if set(reply["states"]) != set(wanted):
            raise InfrastructureError("Nibi reply omitted requested task states")
        result_error = None
        for result in reply["results"]:
            identity = result["id"]
            if identity not in wanted:
                raise InfrastructureError("Nibi returned an unrequested result")
            try:
                reward = self._reward(snapshot[identity], result)
            except InfrastructureError as error:
                result_error = error
                continue
            publish(self.directory / "results" / f"{identity}.json", result, immutable=True)
            with self.condition:
                self.accepted.add(identity)
                future = self.pending.get(identity)
                if future is not None and not future.done():
                    future.set_result(reward)
        if result_error is not None:
            raise result_error
        for identity, state in reply["states"].items():
            if state == "missing":
                raise InfrastructureError(f"Nibi lost durable task {identity}; refusing automatic re-execution")
            self.acknowledged.add(identity)
            request = snapshot[identity]
            if state == "queued" and time.time() - request["created"] > request["queue_timeout_s"]:
                raise InfrastructureError(f"Nibi task {identity} remained queued too long; resume after inspecting its allocation")
        if reply.get("fatal"):
            raise InfrastructureError(reply["fatal"])
        with self.condition:
            self.remote_states.update(reply["states"])
            active = [self.remote_states.get(identity, "upload")
                      for identity, future in self.pending.items() if not future.done()]
        if time.monotonic() - getattr(self, "last_progress", 0) >= 30:
            print(f"[nibi] last observed: {active.count('upload')} awaiting transfer, "
                  f"{active.count('queued')} queued, {active.count('running')} running; "
                  f"{len(self.accepted)} results received in this run", flush=True)
            self.last_progress = time.monotonic()

    def _run(self):
        disconnected = None
        while not self.stop.is_set():
            try:
                self._synchronize()
                if disconnected is not None:
                    print("[nibi] connection restored; collecting existing tasks", flush=True)
                disconnected = None
            except (OSError, subprocess.TimeoutExpired) as error:
                if disconnected is None:
                    disconnected = time.monotonic()
                    print(f"[nibi] disconnected; remote work continues: {error}", flush=True)
                if time.monotonic() - disconnected >= self.outage_s:
                    self._fail(InfrastructureError(f"Nibi unreachable for {self.outage_s:g}s; results remain remote. Resume this run when connected."))
                    return
            except Exception as error:
                self._fail(error)
                return
            self.stop.wait(self.poll_s)

    def _fail(self, error):
        with self.condition:
            self.error = error
            for future in self.pending.values():
                if not future.done():
                    future.set_exception(error)

    def close(self):
        self.stop.set()
        try:
            self._fail(InfrastructureError("Nibi controller stopped; durable remote tasks were retained"))
            if self.thread is not None:
                self.thread.join(timeout=self.transport.timeout + 1)
            self._stop_idle_workers()
        finally:
            self.lock_file.close()

    def finish(self):
        try:
            self.transport.rpc({"action": "stop"})
        except (OSError, subprocess.TimeoutExpired) as error:
            print(f"[nibi] could not release idle worker steps: {error}; workers remain in their allocations", flush=True)

    def release(self, futures):
        with self.condition:
            for identity in list(self.pending):
                if self.pending[identity] in futures:
                    self.pending.pop(identity).cancel()
                    self.remote_states.pop(identity, None)
                    if identity in self.accepted:
                        self.requests.pop(identity, None)
                        self.acknowledged.discard(identity)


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
