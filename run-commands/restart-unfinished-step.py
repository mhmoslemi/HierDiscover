#!/usr/bin/env python3
"""Back up an unfinished step and its remote spools; keep the training checkpoint."""

import argparse
from contextlib import ExitStack
import fcntl
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.nibi import NibiEvaluator, SSHTransport, source_bundle
from evaluation.nibi_worker import InfrastructureError, publish, read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    checkpoint_path = run / "training_state.pt"
    if not checkpoint_path.is_file():
        raise InfrastructureError("No saved training checkpoint; nothing safe to restart from")

    with ExitStack() as stack:
        lock = stack.enter_context((run / ".remote_step_restart.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for name in ("evaluation_routes", "nibi_eval", "vulcan_eval"):
            directory = run / name
            if directory.exists():
                handle = stack.enter_context((directory / "controller.lock").open("a"))
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise InfrastructureError("Stop the trainer before restarting its unfinished step") from error

        import torch
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=False, mmap=True)
        step = int(state["next_step"])
        if step < 1 or not (run / state["adapter_dir"]).is_dir():
            raise InfrastructureError("A completed-step checkpoint and its adapter are required")
        del state
        stamp = [checkpoint_path.stat().st_size, checkpoint_path.stat().st_mtime_ns]
        journal = run / ".remote_step_restart.json"
        if journal.exists():
            plan = read(journal)
            if plan["step"] != step or plan["checkpoint"] != stamp:
                raise InfrastructureError("Training checkpoint changed during recovery")
        else:
            paths = [f"step{step:02d}", f"critic/step{step:02d}",
                     f".exact_spo_rs_overflow_step{step:04d}.pt",
                     "evaluation_routes", "nibi_eval", "vulcan_eval"]
            marker = run / ".exact_sharded_recovery.json"
            if marker.exists():
                recovery = read(marker)
                if int(recovery["step"]) != step:
                    raise InfrastructureError("Partial-gradient marker does not match the checkpoint")
                paths.append(marker.name)
                gradient = recovery.get("overflow_gradient_file")
                if gradient:
                    if Path(gradient).name != gradient:
                        raise InfrastructureError("Invalid partial-gradient filename")
                    paths.append(gradient)
            if not any((run / path).exists() for path in paths):
                print(f"Already ready to resume at step {step}.")
                return
            # A later step would contradict the checkpoint we are preserving.
            for directory in run.glob("step[0-9]*"):
                if directory.name[4:].isdigit() and int(directory.name[4:]) > step:
                    raise InfrastructureError("Found artifacts after the checkpoint's unfinished step")
            backup = f"_restarted_steps/remote-step{step:02d}-{uuid.uuid4().hex[:12]}"
            plan = {"step": step, "checkpoint": stamp, "backup": backup,
                    "paths": [p for p in paths if (run / p).exists()]}
            publish(journal, plan, immutable=True)

        backup = run / plan["backup"]
        backup.mkdir(parents=True, exist_ok=True)
        print(f"Keeping the checkpoint through step {step - 1}. Step {step} will be generated again.", flush=True)
        for name in ("nibi_eval", "vulcan_eval"):
            directory = run / name
            if not (directory / "identity.json").exists():
                continue
            identity = read(directory / "identity.json")
            retired = backup / f"retired-{identity['run_id']}.json"
            if retired.exists():
                continue
            host, python, root = identity["endpoint"]
            # Historical single-Vulcan runs also used the nibi_eval folder.
            saved_backend = read(run / "config.json").get("evaluation_backend")
            backend = ("vulcan" if name == "vulcan_eval" or saved_backend == "vulcan" else "nibi")
            cfg = SimpleNamespace(evaluation_backend=backend, nibi_host=host,
                                  nibi_python=python, nibi_root=root)
            transport = SSHTransport(cfg, uuid.uuid4().hex, source_bundle(backend))
            owner = SimpleNamespace(label=backend, stop=threading.Event())
            retry = lambda operation: NibiEvaluator._startup_retry(owner, operation)
            try:
                retry(transport.bootstrap)
                requests = {p.stem: read(p)["digest"] for p in (directory / "requests").glob("*.json")}
                last_notice = 0
                while True:
                    reply = retry(lambda: transport.rpc({"action": "retire_legacy",
                                  "identity": identity, "requests": requests}))
                    if not reply["waiting"]:
                        break
                    if time.monotonic() - last_notice >= 30:
                        print(f"[{backend}] waiting for this run's remaining sandboxes/workers to exit; "
                              "allocations are kept", flush=True)
                        last_notice = time.monotonic()
                    time.sleep(2)
                publish(retired, {}, immutable=True)
            finally:
                transport.close()

        if [checkpoint_path.stat().st_size, checkpoint_path.stat().st_mtime_ns] != stamp:
            raise InfrastructureError("Checkpoint changed; trainer must remain stopped")
        for name in plan["paths"]:
            source, target = run / name, backup / name
            if source.exists():
                if target.exists():
                    raise InfrastructureError(f"Both recovery source and backup exist: {name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                source.rename(target)
        publish(backup / "manifest.json", plan, immutable=True)
        journal.unlink()
        print(f"Backup: {backup}\nReady to resume step {step} with the job IDs in YAML.")


if __name__ == "__main__":
    main()
