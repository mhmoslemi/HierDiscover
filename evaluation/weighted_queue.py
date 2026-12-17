"""Durable Erdős/AHC admission with one pool of exclusive logical CPU IDs."""

from collections import Counter, OrderedDict
import json
import math
import os
import time

from config_validation import AHC_PROBLEMS, WEIGHTED_EVALUATION_PROBLEMS
from evaluation.shared_service import SharedQueue, canonical


EXECUTION_KEYS = ("eval_cpus", "budget_s", "sandbox_timeout_s", "local_eval_workers")


def select_ahc_problem(configs):
    names = AHC_PROBLEMS.intersection(configs)
    if len(names) > 1:
        raise ValueError("Weighted evaluation supports one AHC problem per suite")
    return next(iter(names), None)


def ahc_admission(cpu_count, cfg):
    # Leave room for compilation, Ray startup, judging and serialization inside
    # the unchanged watchdog. These are CPU reservations, not extra time limits.
    floor = max(2, math.ceil(150 * cfg["budget_s"] / (0.4 * cfg["sandbox_timeout_s"])))
    if floor > cpu_count:
        raise ValueError(f"AHC needs at least {floor} evaluation CPUs for its configured budget/watchdog")
    return floor


class WeightedQueue(SharedQueue):
    supported_problems = WEIGHTED_EVALUATION_PROBLEMS
    pair_cpus = None  # CPUs are leased per request here, not owned as a fixed pair.

    def __init__(self, state_dir, cpu_ids, configs, *, ahc_evaluator=None,
                 launch=None, start_dispatch=True):
        self.cpu_ids = tuple(cpu_ids)
        if (len(self.cpu_ids) < 2 or len(set(self.cpu_ids)) != len(self.cpu_ids)
                or any(cpu < 0 for cpu in self.cpu_ids)):
            raise ValueError("Weighted evaluation needs at least two distinct nonnegative CPU IDs")
        if not configs or set(configs) - self.supported_problems:
            raise ValueError(f"Weighted evaluation supports {sorted(self.supported_problems)}")
        self.ahc_problem = select_ahc_problem(configs)
        self.configs = {name: dict(cfg) for name, cfg in configs.items()}
        for name, cfg in self.configs.items():
            expected = 2 if name == "erdos" else 1
            if cfg.get("eval_cpus") != expected:
                raise ValueError(f"{name} requires eval_cpus={expected}")
            for key in ("budget_s", "sandbox_timeout_s", "local_eval_workers"):
                value = cfg.get(key)
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"{name} needs a positive finite {key}")
            if not isinstance(cfg["local_eval_workers"], int):
                raise ValueError("local_eval_workers must be an integer")
        self.ahc_floor = ahc_admission(len(self.cpu_ids), configs[self.ahc_problem]) if self.ahc_problem else 0
        if "erdos" in configs and len(self.cpu_ids) < self.ahc_floor + 2:
            raise ValueError("CPU budget must fit AHC's minimum allowance and one two-CPU Erdős evaluation")
        self.enabled = set(configs)
        self.ahc_evaluator = ahc_evaluator
        self.allocations = {}
        self.tokens = {}
        self.leases = OrderedDict()
        self.costs = Counter()
        self.started = {}
        self.metadata = {}
        self.estimates = {name: cfg["budget_s"] * (150 if name == self.ahc_problem else cfg["eval_cpus"])
                          for name, cfg in configs.items()}
        super().__init__(state_dir, [], launch=launch, start_dispatch=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS cpu_costs (problem TEXT PRIMARY KEY, seconds REAL NOT NULL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS retired_tasks (problem TEXT PRIMARY KEY)")
        self.enabled.difference_update(row[0] for row in self.db.execute("SELECT problem FROM retired_tasks"))
        for name, seconds in self.db.execute("SELECT problem,seconds FROM cpu_costs"):
            if name in self.estimates:
                self.estimates[name] = seconds
        for row in self.db.execute("SELECT sequence,payload FROM jobs WHERE state='queued'"):
            self.metadata[row["sequence"]] = json.loads(row["payload"])["config"]
        self.db.commit()
        if start_dispatch:
            self.thread.start()

    def submit(self, namespace, identity, payload):
        cfg = payload.get("config", {})
        name = cfg.get("problem")
        if name not in self.configs:
            raise ValueError("Task is not in this suite's evaluation plan")
        for key in EXECUTION_KEYS:
            if cfg.get(key) != self.configs[name][key]:
                raise ValueError(f"{name} {key} differs from the suite's launch snapshot")
        if name == self.ahc_problem:
            if os.path.abspath(cfg.get("eval_python", "")) != os.path.abspath(self.configs[name]["eval_python"]):
                raise ValueError("AHC interpreter differs from the suite's launch snapshot")
        with self.condition:
            if name not in self.enabled:
                raise RuntimeError(f"{name} has retired from this suite")
            result = super().submit(namespace, identity, payload)
            if result["state"] in {"queued", "running"}:
                self.metadata[result["sequence"]] = dict(cfg)
            return result

    def _free_cpus(self):
        occupied = {cpu for cpus in self.allocations.values() for cpu in cpus}
        occupied.update(lease["cpu"] for lease in self.leases.values() if lease["cpu"] is not None)
        return [cpu for cpu in self.cpu_ids if cpu not in occupied]

    def _running(self, name):
        return [sequence for sequence in self.active if self.metadata[sequence]["problem"] == name]

    def _queued(self):
        result = {name: [] for name in self.configs}
        for row in self.db.execute("SELECT sequence FROM jobs WHERE state='queued' ORDER BY sequence"):
            result[self.metadata[row[0]]["problem"]].append(row[0])
        return result

    def _ahc_target(self, queued):
        if self.ahc_problem is None:
            return 0
        active = self._running(self.ahc_problem)
        minimum = self.ahc_floor * max(len(active), int(self.ahc_problem in self.enabled))
        remaining = {}
        now = time.monotonic()
        for name in self.configs:
            remaining[name] = len(queued[name]) * self.estimates[name]
            for sequence in self._running(name):
                used = ((now - self.started[sequence]) * 2 if name == "erdos" else self.costs[sequence])
                remaining[name] += max(self.estimates[name] * 0.1, self.estimates[name] - used)
        total = sum(remaining.values())
        desired = round(len(self.cpu_ids) * remaining.get(self.ahc_problem, 0) / total) if total else minimum
        maximum = len(self.cpu_ids) - (2 if remaining.get("erdos", 0) else 0)
        return min(maximum, max(minimum, desired))

    def health(self):
        with self.condition:
            result = super().health()
            capacities = {name: min(cfg["local_eval_workers"], len(self.cpu_ids) // cfg["eval_cpus"])
                          for name, cfg in self.configs.items()}
            if self.ahc_problem in capacities:
                capacities[self.ahc_problem] = min(capacities[self.ahc_problem], 4, len(self.cpu_ids) // self.ahc_floor,
                                                   1 + math.ceil(len(self.cpu_ids) / 150))
            result.update(mode="weighted", workers=sum(capacities.values()), cpu_count=len(self.cpu_ids),
                          cpu_ids=list(self.cpu_ids), candidate_capacity=capacities,
                          supported_problems=sorted(self.configs), free_cpu_count=len(self._free_cpus()),
                          erdos_running=len(self._running("erdos")), ahc_running=len(self._running(self.ahc_problem)),
                          ahc_cpu_leases=sum(lease["cpu"] is not None for lease in self.leases.values()),
                          ahc_reserved_minimum=self.ahc_floor if self.ahc_problem in self.enabled else 0,
                          estimated_cpu_seconds=dict(self.estimates))
            if self.ahc_evaluator is not None:
                result["ahc_identity"] = self.ahc_evaluator.identity
            return result

    def retire_task(self, problem):
        with self.condition:
            if problem not in self.configs:
                raise ValueError("Unknown suite task")
            namespaces = {row["namespace"] for row in self.db.execute(
                "SELECT sequence,namespace FROM jobs WHERE state IN ('queued','running')")
                if self.metadata[row["sequence"]]["problem"] == problem}
            for namespace in namespaces:
                self.cancel(namespace)
            self.enabled.discard(problem)
            self.db.execute("INSERT OR IGNORE INTO retired_tasks VALUES(?)", (problem,))
            self.db.commit()
            self.condition.notify_all()
        return {"retired": problem}

    def cpu_lease(self, token, identity, pid):
        if (not isinstance(identity, str) or not identity or len(identity) > 128
                or isinstance(pid, bool) or not isinstance(pid, int) or pid < 1):
            raise ValueError("Invalid CPU lease identity")
        with self.condition:
            sequence = self.tokens.get(token)
            if (sequence not in self.active or self.metadata[sequence]["problem"] != self.ahc_problem
                    or self.failure or self.stopping):
                raise RuntimeError("AHC candidate is no longer admitted")
            lease = self.leases.get(identity)
            if lease is None:
                lease = self.leases[identity] = {"sequence": sequence, "token": token, "pid": pid,
                                                "cpu": None, "started": None}
                self.condition.notify_all()
            if lease["token"] != token or lease["pid"] != pid:
                raise ValueError("CPU lease identity was reused")
            self.condition.wait_for(lambda: lease["cpu"] is not None or token not in self.tokens
                                    or self.failure or self.stopping, timeout=10)
            if token not in self.tokens or self.failure or self.stopping:
                raise RuntimeError("AHC candidate stopped while awaiting a CPU")
            return {"cpu": lease["cpu"]}

    def cpu_release(self, token, identity):
        with self.condition:
            lease = self.leases.get(identity)
            if lease is not None:
                if lease["token"] != token:
                    raise ValueError("CPU lease belongs to another candidate")
                if lease["started"] is not None:
                    self.costs[lease["sequence"]] += max(0, time.monotonic() - lease["started"])
                del self.leases[identity]
                self.condition.notify_all()
        return {"released": True}

    def _worker_environment(self, row):
        if json.loads(row["payload"])["config"]["problem"] == self.ahc_problem:
            if self.ahc_evaluator is None:
                raise RuntimeError("AHC case service is unavailable")
            return {"TTT_SHARED_AHC_SOCKET": str(self.ahc_evaluator.socket_path)}
        return {}

    def _release_resources(self, row, response=None):
        sequence, token = row["sequence"], row["token"]
        allocation = self.allocations.pop(sequence, ())
        self.tokens.pop(token, None)
        for identity, lease in list(self.leases.items()):
            if lease["token"] == token:
                self.cpu_release(token, identity)
        started = self.started.pop(sequence, time.monotonic())
        cost = max(0.001, ((time.monotonic() - started) * len(allocation)
                          if allocation else self.costs[sequence]))
        self.costs.pop(sequence, None)
        cfg = self.metadata.pop(sequence, None)
        if cfg is not None and response and response.get("reward", {}).get("valid"):
            name = cfg["problem"]
            self.estimates[name] = 0.8 * self.estimates[name] + 0.2 * cost
            self.db.execute("INSERT OR REPLACE INTO cpu_costs VALUES(?,?)", (name, self.estimates[name]))
        self.condition.notify_all()

    def _start(self, sequence, cpus):
        row = self.db.execute("SELECT * FROM jobs WHERE sequence=?", (sequence,)).fetchone()
        cfg = self.metadata[sequence]
        self.db.execute("UPDATE jobs SET state='running',slot=?,started=? WHERE sequence=?",
                        (sequence, time.time(), sequence))
        self.db.commit()
        self.started[sequence] = time.monotonic()
        self.tokens[row["token"]] = sequence
        if cfg["problem"] == "erdos":
            self.allocations[sequence] = tuple(cpus)
        try:
            process = self.launch(row, cpus)
            self.active[sequence] = (sequence, process,
                                     time.monotonic() + cfg["sandbox_timeout_s"] + 120)
        except Exception as error:
            self._release_resources(row)
            self.db.execute("UPDATE jobs SET state='failed',result=?,payload='',finished=? WHERE sequence=?",
                            (canonical({"error": f"Cannot start evaluator: {error}"}), time.time(), sequence))
            self.db.commit()
            self._clean_files(sequence)

    def _schedule(self):
        self._collect_completed()
        queued = self._queued()
        target = self._ahc_target(queued)
        if queued.get(self.ahc_problem):
            capacity = min(target, len(self.cpu_ids) - sum(map(len, self.allocations.values())))
            limit = min(self.configs[self.ahc_problem]["local_eval_workers"], 4,
                        capacity // self.ahc_floor, 1 + math.ceil(capacity / 150))
            for sequence in queued[self.ahc_problem][:max(0, limit - len(self._running(self.ahc_problem)))]:
                self._start(sequence, self.cpu_ids)
        free = self._free_cpus()
        if queued.get("erdos"):
            limit = min(self.configs["erdos"]["local_eval_workers"], (len(self.cpu_ids) - target) // 2)
            count = min(len(free) // 2, max(0, limit - len(self._running("erdos"))))
            for sequence in queued["erdos"][:count]:
                self._start(sequence, free[:2])
                del free[:2]
            # Let two CPUs accumulate when a long evaluation is owed capacity.
            # Otherwise one-CPU case requests could repeatedly consume the first.
            if count < len(queued["erdos"]) and len(self._running("erdos")) < limit:
                free = []
        pending = sorted((lease for lease in self.leases.values() if lease["cpu"] is None),
                         key=lambda lease: lease["sequence"])
        for lease, cpu in zip(pending, free):
            lease.update(cpu=cpu, started=time.monotonic())
        self.condition.notify_all()

    def _dispatch(self):
        try:
            while True:
                with self.condition:
                    if self.stopping:
                        return
                    if self.ahc_evaluator is not None and self.ahc_evaluator.process.poll() is not None:
                        raise RuntimeError("AHC case service exited")
                    self._schedule()
                    self.condition.wait(timeout=0.1)
        except BaseException as error:
            with self.condition:
                self.failure = f"Weighted evaluator dispatch failed: {type(error).__name__}: {error}"
                self.condition.notify_all()
