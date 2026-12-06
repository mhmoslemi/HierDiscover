"""Transfer-only endpoint, deliberately outside the immutable evaluation bundle."""

import json
from pathlib import Path
import re
import sys
import time

if __name__ == "__main__" and sys.argv[2:3] == ["vulcan"]:
    from evaluation import vulcan_worker as worker
else:
    from evaluation import nibi_worker as worker


BATCH_COUNT = 32
BATCH_BYTES = 8 * 1024**2


class Exchange:
    def __init__(self, root, progress=lambda phase: None):
        self.root = Path(root)
        self.progress = progress
        self.last_health = 0
        self.health_error = None
        self.health_warning = None
        self.queued_checked = set()

    def handle(self, payload):
        action = payload["action"]
        self.progress(action)
        if action == "start":
            if payload.get("recover") and not all((self.root / name).is_file()
                                                  for name in ("contract.json", "allocations.json")):
                raise worker.InfrastructureError("Saved Nibi spool is missing; refusing to recreate retained workers")
            return worker.start(self.root, payload["contract"], recover=payload.get("recover", False))
        if action == "sync":
            return self.sync(payload["requests"], payload["wanted"])
        if action == "retire_legacy":
            return self.retire_legacy(payload["identity"], payload["requests"])
        if action == "retire_checkpoint":
            return self.retire_checkpoint(payload["identity"], payload["next_step"], payload["jobs"])
        if action == "collect_legacy":
            return self.collect_legacy(payload["identity"], payload["wanted"])
        if action == "stop_idle":
            return worker.stop_idle(self.root, payload["contract"])
        if action == "retire_idle":
            return worker.retire_idle(self.root, payload["runs"])
        if action == "stop":
            worker.publish(self.root / "stop.json", {})
            return {}
        raise ValueError(f"Unknown Nibi exchange action: {action}")

    def legacy_root(self, identity, *, allow_unstarted=False):
        run_id = identity["run_id"]
        if not re.fullmatch(r"[0-9a-f]{32}", run_id) or run_id == self.root.name:
            raise ValueError("Invalid legacy run ID")
        root = self.root.parent / run_id
        if allow_unstarted and not (root / "contract.json").exists():
            if next((root / "tasks").glob("*/request.json"), None) is not None:
                raise worker.InfrastructureError("Legacy tasks exist without their contract")
            return root
        if worker.read(root / "contract.json") != identity["contract"]:
            raise worker.InfrastructureError("Legacy evaluation contract changed")
        return root

    def retire_legacy(self, identity, requests):
        root = self.legacy_root(identity, allow_unstarted=not requests)
        for path in (root / "tasks").glob("*/request.json"):
            request = worker.read(path)
            if requests.get(request["id"]) != request["digest"]:
                raise worker.InfrastructureError(f"Unrecognized legacy task: {request['id']}")
        # Cooperative exit: finish already claimed tasks, leave queued tasks untouched.
        # Only these worker steps exit; their enclosing allocations stay running.
        worker.publish(root / "stop.json", {})
        waiting = []
        allocations = root / "allocations.json"
        if not allocations.exists():
            if requests:
                raise worker.InfrastructureError("Legacy allocations are missing")
            return {"waiting": []}
        for allocation in worker.read(allocations):
            pool = root / "pools" / allocation["job"]
            if not (pool / "launch").exists():
                continue
            path = pool / "supervisor.json"
            state = worker.read(path) if path.exists() else {}
            if not state.get("error"):
                if time.time() - state.get("time", (pool / "launch").stat().st_mtime) > 90:
                    raise worker.InfrastructureError(f"Cannot confirm legacy worker exit: {pool}")
                waiting.append(allocation["job"])
        return {"waiting": waiting}

    def retire_checkpoint(self, identity, next_step, jobs):
        if not isinstance(next_step, int) or next_step < 1:
            raise ValueError("Invalid checkpoint cursor")
        root = self.legacy_root(identity, allow_unstarted=True)
        for index, path in enumerate((root / "tasks").glob("*/request.json")):
            task = worker.task_id(path.parent.name)
            if int(task.split("-", 1)[0][4:]) >= next_step or not path.with_name("result.json").exists():
                raise worker.InfrastructureError(
                    f"Cannot replace worker pools with unfinished remote work: {task}")
            if index % BATCH_COUNT == 0:
                self.progress("checking completed tasks before pool restart")
        worker.publish(root / "stop.json", {})
        allocations = root / "allocations.json"
        waiting = []
        for row in worker.read(allocations) if allocations.exists() else []:
            # Removed/expired allocations need not be reachable to use new ones.
            if row["job"] not in jobs:
                continue
            pool = root / "pools" / row["job"]
            if not (pool / "launch").exists():
                continue
            path = pool / "supervisor.json"
            state = worker.read(path) if path.exists() else {}
            if not state.get("error"):
                if time.time() - state.get("time", (pool / "launch").stat().st_mtime) > 90:
                    raise worker.InfrastructureError(f"Cannot confirm previous worker exit: {pool}")
                waiting.append(row["job"])
        return {"waiting": waiting}

    def collect_legacy(self, identity, wanted):
        root = self.legacy_root(identity)
        results, missing, size = [], [], 0
        for identity in wanted:
            directory = root / "tasks" / worker.task_id(identity)
            path = directory / "result.json"
            if path.exists():
                length = path.stat().st_size
                if results and (len(results) >= BATCH_COUNT or size + length > BATCH_BYTES):
                    break
                results.append(worker.read(path))
                size += length
            elif (directory / "claim").exists():
                raise worker.InfrastructureError(
                    f"Legacy task {identity} was claimed but has no result; refusing to repeat it")
            else:
                missing.append(identity)
        return {"results": results, "missing": missing}

    def ingest(self, request, contract):
        worker.validate_request(request)
        if (request["payload"]["deployment"] != contract["deployment"]
                or request["payload"]["config"] != contract["config"]
                or request["allocation"] not in contract["jobs"]):
            raise worker.InfrastructureError("Request does not match this run's evaluation contract")
        directory = self.root / "tasks" / request["id"]
        path = directory / "request.json"
        if path.is_file():
            if worker.canonical(worker.read(path)) != worker.canonical(request):
                raise worker.InfrastructureError(f"Immutable Nibi input changed: {path}")
            marker = self.root / "queue" / request["allocation"] / f"{request['created']:.6f}-{request['id']}"
            if (directory / "claim").exists() or (directory / "result.json").exists() or marker.exists():
                return
        # Also repairs an upload interrupted between publishing the request and its queue marker.
        worker.ingest(self.root, request)

    def health(self):
        if time.monotonic() - self.last_health < 30:
            return
        self.progress("checking worker heartbeats")
        errors, warnings = [], []
        for row in worker.read(self.root / "allocations.json"):
            path = self.root / "pools" / row["job"] / "supervisor.json"
            if not path.is_file():
                warnings.append(f"{row['job']}: heartbeat unavailable")
                continue
            state = worker.read(path)
            if state.get("error"):
                errors.append(f"{row['job']}: {state['error']}; log: {path.with_name('srun.log')}")
            elif time.time() - state["time"] > 90:
                warnings.append(f"{row['job']}: heartbeat delayed")
        self.health_error = "; ".join(errors) or None
        self.health_warning = "; ".join(warnings) or None
        self.last_health = time.monotonic()

    def sync(self, requests, wanted):
        started = time.monotonic()
        contract = worker.read(self.root / "contract.json")
        self.progress("saving requests")
        for index, request in enumerate(requests):
            self.ingest(request, contract)
            self.queued_checked.add(request["id"])
            self.progress(f"saved request {index + 1}/{len(requests)}")
        ingested = time.monotonic()
        self.progress("collecting results")
        results, states, fatal = [], {}, None
        queued_for = {}
        result_bytes = 0
        more_results = False
        for index, identity in enumerate(wanted):
            directory = self.root / "tasks" / worker.task_id(identity)
            path = directory / "result.json"
            if path.is_file():
                states[identity] = "done"
                size = path.stat().st_size
                # One oversized result must still be deliverable.
                if len(results) < BATCH_COUNT and (not results or result_bytes + size <= BATCH_BYTES):
                    results.append(worker.read(path))
                    result_bytes += size
                else:
                    more_results = True
            elif (directory / "claim").exists():
                states[identity] = "running"
                path = directory / "started.json"
                since = worker.read(path)["time"] if path.is_file() else (directory / "claim").stat().st_mtime
                cfg = contract["config"]
                if time.time() - since > cfg["sandbox_timeout_s"] + cfg.get("verification_timeout_s", 0) + 180:
                    fatal = f"Worker lost while evaluating {identity}; task will not be repeated"
            else:
                path = directory / "request.json"
                if path.is_file():
                    if identity not in self.queued_checked:
                        # A legacy upload may have stopped before publishing its queue marker.
                        self.ingest(worker.read(path), contract)
                        self.queued_checked.add(identity)
                    states[identity] = "queued"
                    queued_for[identity] = max(0, time.time() - path.stat().st_mtime)
                else:
                    states[identity] = "missing"
            if (index + 1) % BATCH_COUNT == 0:
                self.progress(f"checked {index + 1}/{len(wanted)} tasks")
        collected = time.monotonic()
        unfinished = any(state in {"queued", "running"} for state in states.values())
        if unfinished:
            self.health()
            fatal = fatal or self.health_error
        return {"results": results, "states": states, "fatal": fatal,
                "queued_for": queued_for,
                "more_results": more_results,
                "warning": self.health_warning if unfinished else None,
                "timings": {"save": ingested - started, "collect": collected - ingested,
                            "health": time.monotonic() - collected}}


def serve(root):
    def emit(value):
        print(worker.canonical(value), flush=True)

    exchange = Exchange(root, progress=lambda phase: emit({"phase": phase}))
    emit({"phase": "ready"})
    for line in sys.stdin:
        try:
            reply = exchange.handle(json.loads(line))
        except OSError as error:
            reply = {"transport_error": f"Remote storage: {type(error).__name__}: {error}"}
        except Exception as error:
            reply = {"error": f"{type(error).__name__}: {error}"}
        emit({"reply": reply})


if __name__ == "__main__":
    serve(Path(sys.argv[1]).resolve())
