"""Restart remote worker pools only at a durable training checkpoint boundary."""

from contextlib import closing
import fcntl
from pathlib import Path
import re
import time
from types import SimpleNamespace
import uuid

from evaluation.nibi_worker import InfrastructureError, publish, read, task_id


def task_step(identity):
    task_id(identity)
    return int(identity.split("-", 1)[0][4:])


def at_checkpoint(run_dir, next_step):
    root = Path(run_dir)
    if next_step is None or next_step < 1 or not (root / "training_state.pt").is_file():
        return False
    for name in ("nibi_eval", "vulcan_eval", "evaluation_routes"):
        for folder in ("requests", "assignments"):
            if any(task_step(p.stem) >= next_step for p in (root / name / folder).glob("*.json")):
                return False
    # Parents alone can be retained; generated rollouts belong to an unfinished step.
    for path in root.glob("step*/step*_group*_rollout*.meta.json"):
        match = re.match(r"step(\d+)_", path.name)
        if match and int(match[1]) >= next_step:
            return False
    return True


def require_checkpoint(run_dir, next_step):
    if not at_checkpoint(run_dir, next_step):
        raise InfrastructureError(
            "Remote job IDs can change only after a saved training checkpoint, before "
            "the next step has rollouts or evaluation requests. Finish the unfinished "
            "step with its original jobs first; no tasks were moved or repeated.")


def retire_pool(evaluator, identity, next_step, jobs):
    last_notice = 0
    while True:
        reply = evaluator._startup_retry(lambda: evaluator.transport.rpc({
            "action": "retire_checkpoint", "identity": identity,
            "next_step": next_step, "jobs": jobs}))
        if not reply["waiting"]:
            return
        if time.monotonic() - last_notice >= 30:
            print(f"[{evaluator.label}] releasing previous idle worker steps; "
                  "CPU allocations retained", flush=True)
            last_notice = time.monotonic()
        if evaluator.stop.wait(2):
            raise InfrastructureError("Remote pool restart interrupted")


def restart_pool(evaluator, cfg, files, identity, transport_factory, next_step):
    require_checkpoint(evaluator.directory.parent, next_step)
    plan_path = evaluator.directory / "pool_history" / f"{identity['run_id']}.json"
    if plan_path.exists():
        plan = read(plan_path)
        if (plan["old"] != identity or plan["new"]["contract"] != evaluator.contract
                or plan["new"]["first_step"] != next_step):
            raise InfrastructureError("Resume the interrupted pool switch with the same requested job IDs")
    else:
        plan = {"old": identity, "new": {"run_id": uuid.uuid4().hex,
                "contract": evaluator.contract, "endpoint": identity["endpoint"],
                "first_step": next_step}}
        publish(plan_path, plan, immutable=True)
    evaluator.transport = transport_factory(cfg, plan["new"]["run_id"], files)
    evaluator._startup_retry(evaluator.transport.bootstrap)
    retire_pool(evaluator, identity, next_step, evaluator.contract["jobs"])
    # Historical requests/results stay untouched. The new pool accepts only future steps.
    publish(evaluator.directory / "identity.json", plan["new"])
    (evaluator.directory / "workers_stop_requested.json").unlink(missing_ok=True)
    print(f"[{evaluator.label}] checkpoint {next_step}: starting fresh worker pool on jobs "
          + ",".join(evaluator.contract["jobs"]), flush=True)
    return plan["new"]


def retire_removed_backend(run_dir, name, next_step):
    from evaluation.nibi import NibiEvaluator, SSHTransport, source_bundle
    import threading

    require_checkpoint(run_dir, next_step)
    directory = Path(run_dir) / f"{name}_eval"
    if not (directory / "identity.json").exists():
        return
    with (directory / "controller.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise InfrastructureError(f"Another controller owns {directory}") from error
        identity = read(directory / "identity.json")
        marker = directory / "retired_at_checkpoint.json"
        if marker.exists() and read(marker).get("run_id") == identity["run_id"]:
            return
        host, python, root = identity["endpoint"]
        cfg = SimpleNamespace(evaluation_backend=name, nibi_host=host,
                              nibi_python=python, nibi_root=root)
        transport = SSHTransport(cfg, uuid.uuid4().hex, source_bundle(name))
        owner = SimpleNamespace(label=name, transport=transport, stop=threading.Event())
        owner._startup_retry = lambda operation: NibiEvaluator._startup_retry(owner, operation)
        with closing(transport):
            owner._startup_retry(transport.bootstrap)
            retire_pool(owner, identity, next_step, [])
        publish(marker, {"run_id": identity["run_id"], "next_step": next_step})
