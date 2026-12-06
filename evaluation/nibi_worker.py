"""Durable CPU evaluation spool and Nibi workers. SSH only invokes the short RPC command."""

from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time


class InfrastructureError(RuntimeError):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def publish(path, value, *, immutable=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical(value)
    fd, name = tempfile.mkstemp(prefix=".write-", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        if immutable:
            try:
                os.link(name, path)
            except FileExistsError:
                if canonical(read(path)) != payload:
                    raise InfrastructureError(f"Immutable Nibi input changed: {path}")
        else:
            os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def task_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"step\d+-group\d+-rollout\d+", value):
        raise ValueError(f"Invalid Nibi task ID: {value!r}")
    return value


def validate_request(request):
    task_id(request["id"])
    if digest(request["payload"]) != request["digest"]:
        raise InfrastructureError(f"Request digest mismatch: {request['id']}")
    if not str(request["allocation"]).isdigit():
        raise ValueError("Invalid Slurm job ID")


def ingest(root, request):
    validate_request(request)
    directory = Path(root) / "tasks" / request["id"]
    publish(directory / "request.json", request, immutable=True)
    if not (directory / "claim").exists() and not (directory / "result.json").exists():
        marker = f"{request['created']:.6f}-{request['id']}"
        publish(Path(root) / "queue" / request["allocation"] / marker, {}, immutable=True)


def claim(root, allocation, rank):
    queue = Path(root) / "queue" / allocation
    for marker in sorted(queue.glob("[0-9]*")):
        directory = Path(root) / "tasks" / task_id(marker.name.split("-", 1)[1])
        try:
            (directory / "claim").mkdir()
        except FileExistsError:
            marker.unlink(missing_ok=True)
            continue
        request = read(directory / "request.json")
        validate_request(request)
        if request["allocation"] != allocation:
            raise InfrastructureError("Queue allocation mismatch")
        publish(directory / "started.json", {
            "allocation": allocation, "rank": rank, "node": socket.gethostname(),
            "pid": os.getpid(), "time": time.time(),
        }, immutable=True)
        marker.unlink(missing_ok=True)
        return directory
    return None


def evaluate(directory):
    # This entrypoint runs inside a bounded child on the assigned Slurm cores.
    request = read(directory / "request.json")
    validate_request(request)
    payload = request["payload"]
    cfg = dict(payload["config"], isolate_eval=True, cpu_pool_eval=False,
               os_scheduled_cpu_evaluation=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = str(cfg["eval_cpus"])
    from problems.registry import get_problem
    from problems.base import ParentContext

    problem = get_problem(cfg.get("problem", cfg.get("problem_type", "ac1")), cfg)
    problem.sandbox_max_cpus = cfg["eval_cpus"]
    from evaluation.execution import execute_without_scoring
    result, output = execute_without_scoring(
        problem,
        payload["response"], ParentContext(**payload["parent"]), cfg["sandbox_timeout_s"],
        final_answer_text=payload["final_answer"],
        memory_limit_bytes=cfg["eval_memory_mb"] * 1024**2)
    from evaluation.execution import encode_output
    try:
        output = encode_output(output)
    except (TypeError, ValueError, RecursionError) as error:
        result.ran = False
        result.failure_kind = "code"
        result.msg = f"bad_return_value: {error}"
        output = None
    publish(directory / "outcome.json", {"result": asdict(result), "output": output}, immutable=True)


def execute(directory):
    request = read(directory / "request.json")
    cfg = request["payload"]["config"]
    deadline = cfg["sandbox_timeout_s"] + 60
    result = {"id": request["id"], "digest": request["digest"],
              "worker": read(directory / "started.json")}
    with (directory / "worker.log").open("ab") as log:
        child = subprocess.Popen(
            [sys.executable, "-m", "evaluation.nibi_worker", "evaluate", str(directory)],
            stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True)
        try:
            status = child.wait(timeout=deadline)
            if status:
                raise InfrastructureError(f"Evaluator exited {status}; inspect {directory / 'worker.log'}")
            result["execution"] = read(directory / "outcome.json")
        except (subprocess.TimeoutExpired, OSError, ValueError, InfrastructureError) as error:
            result["error"] = str(error)
        finally:
            # A lost worker is never requeued, including after its child was killed.
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
            if sys.platform == "linux":
                # The rank is a subreaper: orphaned sandbox sessions belong to it.
                children = Path(f"/proc/{os.getpid()}/task/{os.getpid()}/children")
                for _ in range(100):
                    pids = children.read_text().split()
                    if not pids:
                        break
                    for pid in map(int, pids):
                        try:
                            os.kill(pid, signal.SIGKILL)
                            os.waitpid(pid, os.WNOHANG)
                        except ProcessLookupError:
                            pass
                    time.sleep(0.01)
                else:
                    raise InfrastructureError("Could not terminate the previous evaluation's child processes")
    publish(directory / "result.json", result, immutable=True)


def memory_mb(value):
    match = re.fullmatch(r"([\d.]+)([KMGT]?)", value, re.I)
    if not match:
        raise InfrastructureError(f"Unrecognized Slurm memory: {value}")
    return int(float(match[1]) * {"": 1, "K": 1 / 1024, "M": 1, "G": 1024, "T": 1024**2}[match[2].upper()])


def allocation_capacity(record, job, cpus_per_eval, memory_per_eval):
    fields = dict(re.findall(r"(\w+)=([^\s]+)", record))
    if (fields.get("JobId") != job or fields.get("JobState") != "RUNNING"
            or fields.get("NumNodes") != "1"
            or fields.get("UserId", "").split("(")[0] != __import__("getpass").getuser()):
        raise InfrastructureError(f"Allocation {job} must be your RUNNING single-node job")
    tres = dict(item.split("=", 1) for item in fields.get("AllocTRES", "").split(",") if "=" in item)
    cpus, memory = int(tres.get("cpu", "0")), memory_mb(tres.get("mem", "0"))
    slots = min(cpus // cpus_per_eval, memory // (memory_per_eval + 256))
    if slots < 1:
        raise InfrastructureError(f"Allocation {job} has insufficient CPU/memory: {tres}")
    return {"job": job, "node": fields["NodeList"], "slots": slots,
            "cpus": cpus_per_eval, "memory_mb": slots * (memory_per_eval + 256)}


def remaining_seconds(record):
    fields = dict(re.findall(r"(\w+)=([^\s]+)", record))

    def seconds(value):
        if value == "UNLIMITED":
            return float("inf")
        days, _, clock = value.rpartition("-")
        hours, minutes, seconds = map(int, clock.split(":"))
        return int(days or 0) * 86400 + hours * 3600 + minutes * 60 + seconds

    try:
        return seconds(fields["TimeLimit"]) - seconds(fields["RunTime"])
    except (KeyError, ValueError) as error:
        raise InfrastructureError("Cannot determine the allocation's remaining wall time") from error


def pool_health(root, allocation):
    directory = Path(root) / "pools" / allocation["job"]
    path = directory / "supervisor.json"
    if not path.is_file():
        if time.time() - (directory / "launch").stat().st_mtime > 90:
            raise InfrastructureError(f"Pool launch was interrupted: {directory}")
        return "starting"
    state = read(path)
    if state.get("error") or time.time() - state["time"] > 90:
        log_path = directory / "srun.log"
        detail = ""
        if log_path.exists():
            with log_path.open("rb") as log:
                log.seek(max(0, log_path.stat().st_size - 4000))
                detail = log.read().decode("utf-8", errors="replace").strip()
        raise InfrastructureError(
            f"Nibi worker pool for allocation {allocation['job']} stopped: {state}; "
            f"log: {log_path}" + (f"\nSlurm output:\n{detail}" if detail else ""))
    ready = list(directory.glob("rank-*.json"))
    if len(ready) != allocation["slots"]:
        return "starting"
    cpus = [cpu for path in ready for cpu in read(path)["cpus"]]
    if len(cpus) != len(set(cpus)):
        raise InfrastructureError(f"Overlapping CPU bindings on allocation {allocation['job']}")
    return "ready"


def stop_idle(root, contract):
    root = Path(root)
    path = root / "contract.json"
    if path.exists() and read(path) != contract:
        raise InfrastructureError(f"Cannot release a pool with a different contract: {root}")
    if next((root / "tasks").glob("*/request.json"), None) is not None:
        return {"stop_requested": False}
    # This tombstone also prevents a delayed startup RPC from reserving CPUs.
    publish(root / "stop.json", {})
    return {"stop_requested": True}


def retire_idle(root, runs):
    results = {}
    for run in runs:
        identity = run["run_id"]
        if not re.fullmatch(r"[0-9a-f]{32}", identity) or identity == Path(root).name:
            raise ValueError("Invalid previous Nibi run ID")
        results[identity] = stop_idle(Path(root).parent / identity, run["contract"])
    return results


def start(root, contract, *, recover=False):
    root = Path(root)
    publish(root / "contract.json", contract, immutable=True)
    allocations_path = root / "allocations.json"
    if allocations_path.exists():
        allocations = read(allocations_path)
        if recover:
            return {"allocations": allocations, "states": ["retained"] * len(allocations)}
    else:
        # Imports fail before reserving steps or loading the training model.
        import numpy
        import scipy
        from problems.registry import get_problem
        get_problem(contract["config"].get("problem", "ac1"), contract["config"])

        allocations = []
        for job in contract["jobs"]:
            record = subprocess.check_output(["scontrol", "show", "job", "-o", job], text=True, timeout=15)
            cfg = contract["config"]
            if remaining_seconds(record) <= cfg["sandbox_timeout_s"] + 180:
                raise InfrastructureError(f"Allocation {job} has too little time left for an evaluation")
            allocations.append(allocation_capacity(record, job, contract["config"]["eval_cpus"],
                                                   contract["config"]["eval_memory_mb"]))
        publish(allocations_path, allocations, immutable=True)
    if (root / "stop.json").exists():
        raise InfrastructureError("This Nibi run finished and released its worker steps; start a new run")
    for allocation in allocations:
        directory = root / "pools" / allocation["job"]
        directory.mkdir(parents=True, exist_ok=True)
        try:
            (directory / "launch").mkdir()
        except FileExistsError:
            continue
        # Claim before spawning: an uncertain launch is an error, never another srun.
        publish(directory / "supervisor.json", {"time": time.time()})
        with (directory / "srun.log").open("ab") as log:
            subprocess.Popen(
                [sys.executable, "-m", "evaluation.nibi_worker", "supervise", str(root), allocation["job"]],
                stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True,
                close_fds=True)
    return {"allocations": allocations, "states": [pool_health(root, row) for row in allocations]}


def supervise(root, job):
    allocation = next(row for row in read(root / "allocations.json") if row["job"] == job)
    directory = root / "pools" / job
    if (root / "stop.json").exists():
        publish(directory / "supervisor.json", {"time": time.time(), "error": "Stopped before srun launch"})
        return
    # Strip inherited job-step settings from the SSH login environment.
    env = {key: value for key, value in os.environ.items() if not key.startswith("SLURM_")}
    command = ["srun", f"--jobid={job}", "--exact", "--exclusive", "--immediate=15", "--kill-on-bad-exit=1",
               "--nodes=1", f"--nodelist={allocation['node']}", f"--ntasks={allocation['slots']}",
               f"--cpus-per-task={allocation['cpus']}", f"--mem={allocation['memory_mb']}M",
               "--cpu-bind=cores", "--input=none", sys.executable, "-m",
               "evaluation.nibi_worker", "worker", str(root), job]
    child = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL)
    while child.poll() is None:
        publish(directory / "supervisor.json", {"time": time.time(), "pid": child.pid})
        time.sleep(5)
    publish(directory / "supervisor.json", {"time": time.time(), "error": f"srun exited {child.returncode}"})


def worker(root, job):
    import ctypes
    if ctypes.CDLL(None, use_errno=True).prctl(36, 1, 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise InfrastructureError("Could not enable sandbox child cleanup")
    rank = int(os.environ["SLURM_PROCID"])
    cfg = read(root / "contract.json")["config"]
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) < cfg["eval_cpus"]:
        raise InfrastructureError(f"Worker CPU affinity too small: {affinity}")
    os.sched_setaffinity(0, affinity[:cfg["eval_cpus"]])
    publish(root / "pools" / job / f"rank-{rank}.json", {
        "rank": rank, "cpus": sorted(os.sched_getaffinity(0)), "node": socket.gethostname(),
    }, immutable=True)
    while True:
        if (root / "stop.json").exists():
            return
        directory = claim(root, job, rank)
        if directory is None:
            time.sleep(2)
        else:
            execute(directory)


def sync(root, requests, wanted):
    contract = read(root / "contract.json")
    for request in requests:
        if (request["payload"]["deployment"] != contract["deployment"]
                or request["payload"]["config"] != contract["config"]
                or request["allocation"] not in contract["jobs"]):
            raise InfrastructureError("Request does not match this run's evaluation contract")
        ingest(root, request)
    results, states, fatal = [], {}, None
    for identity in wanted:
        directory = root / "tasks" / task_id(identity)
        if (directory / "result.json").is_file():
            results.append(read(directory / "result.json"))
            states[identity] = "done"
        elif (directory / "claim").exists():
            states[identity] = "running"
            path = directory / "started.json"
            since = read(path)["time"] if path.is_file() else (directory / "claim").stat().st_mtime
            cfg = contract["config"]
            if time.time() - since > cfg["sandbox_timeout_s"] + 180:
                fatal = f"Worker lost while evaluating {identity}; task will not be repeated"
        else:
            states[identity] = "queued" if (directory / "request.json").exists() else "missing"
    # Completed results are recoverable even after the allocations expire.
    if any(state != "done" for state in states.values()):
        try:
            for row in read(root / "allocations.json"):
                pool_health(root, row)
        except InfrastructureError as error:
            fatal = fatal or str(error)
    return {"results": results, "states": states, "fatal": fatal}


def main():
    action, root, *rest = sys.argv[1:]
    root = Path(root).resolve()
    if action == "rpc":
        try:
            payload = json.load(sys.stdin)
            if payload["action"] == "start":
                result = start(root, payload["contract"], recover=payload.get("recover", False))
            elif payload["action"] == "sync":
                result = sync(root, payload["requests"], payload["wanted"])
            elif payload["action"] == "stop_idle":
                result = stop_idle(root, payload["contract"])
            elif payload["action"] == "retire_idle":
                result = retire_idle(root, payload["runs"])
            elif payload["action"] == "stop":
                publish(root / "stop.json", {})
                result = {}
            else:
                raise ValueError("Unknown RPC action")
        except Exception as error:
            result = {"error": f"{type(error).__name__}: {error}"}
        print(canonical(result), flush=True)
    elif action == "supervise":
        supervise(root, rest[0])
    elif action == "worker":
        worker(root, rest[0])
    elif action == "evaluate":
        evaluate(root)
    else:
        raise ValueError("Unknown worker action")


if __name__ == "__main__":
    main()
