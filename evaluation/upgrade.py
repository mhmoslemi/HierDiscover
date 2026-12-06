"""One-time, restartable transition from remote scoring to local scoring."""

import time
import uuid

from evaluation.nibi_worker import InfrastructureError, digest, publish, read, validate_request


def upgrade_legacy(evaluator, cfg, files, identity, transport_factory):
    directory = evaluator.directory
    plan_path = directory / "execution_upgrade.json"
    if plan_path.exists():
        plan = read(plan_path)
        if plan["old"] != identity or plan["new"]["contract"] != evaluator.contract:
            raise InfrastructureError("Interrupted evaluation upgrade settings changed")
    else:
        plan = {"old": identity, "new": {"run_id": uuid.uuid4().hex,
                "contract": evaluator.contract, "endpoint": identity["endpoint"]}}
        publish(plan_path, plan, immutable=True)
    backup = directory / "before_execution_upgrade"
    if not (backup / "complete.json").exists():
        publish(backup / "identity.json", identity, immutable=True)
        for name in ("requests", "results"):
            for path in (directory / name).glob("*.json"):
                publish(backup / name / path.name, read(path), immutable=True)
        publish(backup / "complete.json", {}, immutable=True)
    requests = {p.stem: read(p) for p in (backup / "requests").glob("*.json")}
    for key, request in requests.items():
        validate_request(request)
        if request["id"] != key:
            raise InfrastructureError("Legacy request filename mismatch")
    evaluator.transport = transport_factory(cfg, plan["new"]["run_id"], files)
    evaluator._startup_retry(evaluator.transport.bootstrap)
    last_notice = 0
    while True:
        reply = evaluator._startup_retry(lambda: evaluator.transport.rpc({
            "action": "retire_legacy", "identity": identity,
            "requests": {key: row["digest"] for key, row in requests.items()}}))
        if not reply["waiting"]:
            break
        if time.monotonic() - last_notice >= 30:
            print(f"[{evaluator.label}] upgrading to local verification: waiting for existing "
                  "remote tasks and worker steps to finish; allocations are retained", flush=True)
            last_notice = time.monotonic()
        if evaluator.stop.wait(2):
            raise InfrastructureError("Evaluation upgrade interrupted")
    remaining = [key for key in requests
                 if not (backup / "results" / f"{key}.json").exists()
                 and not (backup / "collected" / f"{key}.json").exists()]
    while remaining:
        reply = evaluator._startup_retry(lambda: evaluator.transport.rpc({
            "action": "collect_legacy", "identity": identity, "wanted": remaining}))
        completed = set()
        for result in reply["results"]:
            key = result["id"]
            if key not in remaining or result["digest"] != requests[key]["digest"]:
                raise InfrastructureError("Legacy result identity mismatch")
            publish(backup / "collected" / f"{key}.json", result, immutable=True)
            completed.add(key)
        for key in reply["missing"]:
            if key not in remaining:
                raise InfrastructureError("Unexpected legacy task state")
            publish(backup / "collected" / f"{key}.json", None, immutable=True)
            completed.add(key)
        if not completed:
            raise InfrastructureError("Legacy result collection made no progress")
        remaining = [key for key in remaining if key not in completed]
    for key, request in requests.items():
        cached = backup / "results" / f"{key}.json"
        result = read(cached) if cached.exists() else read(backup / "collected" / f"{key}.json")
        if result is not None:
            if result.get("error"):
                raise InfrastructureError(
                    f"Legacy task {key} failed: {result['error']}. Its worker did not save "
                    "the sandbox output, so moving verification locally cannot recover it. "
                    "The original task/result is retained in before_execution_upgrade; "
                    "no generated program was repeated.")
            evaluator._reward(request, result)
        request["payload"]["config"] = evaluator.config
        request["payload"]["deployment"] = evaluator.contract["deployment"]
        request["digest"] = digest(request["payload"])
        publish(directory / "requests" / f"{key}.json", request)
        if result is not None:
            result["digest"] = request["digest"]
            publish(directory / "results" / f"{key}.json", result)
    publish(directory / "identity.json", plan["new"])
    (directory / "workers_stop_requested.json").unlink(missing_ok=True)
    print(f"[{evaluator.label}] upgraded to remote execution + local verification; "
          "completed rewards retained", flush=True)
    return plan["new"]
