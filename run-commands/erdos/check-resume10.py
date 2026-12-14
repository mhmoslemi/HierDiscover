#!/usr/bin/env python3
"""Recover step-9 search results while retaining B300's model and optimizer."""

import json
from contextlib import ExitStack
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
STEP9_BEST = 0.3808709281053527


def fingerprint(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def prepare_run(source, bundle, destination):
    """Copy step-9 search results, retaining B300's existing model and optimizer."""
    import torch
    from experiment_io import append_step_result

    source, bundle, destination = map(lambda p: Path(p).resolve(), (source, bundle, destination))
    if destination.exists():
        return check_run(destination)
    with ExitStack() as locks:
        # One preparation at a time, and never read a changing learner.
        for path in (destination.parent / f".{destination.name}.prepare.lock", source / ".resume.lock"):
            handle = locks.enter_context(path.open("a"))
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Stop this Erdős run before preparing its recovery") from error
        if destination.exists():
            return check_run(destination)
        manifest = json.loads((bundle / "manifest.json").read_text())
        for name, expected in manifest["files"].items():
            path = bundle / name
            if not path.resolve().is_relative_to(bundle):
                raise ValueError("Invalid recovery bundle path")
            data = path.read_bytes()
            if len(data) != expected["size"] or hashlib.sha256(data).hexdigest() != expected["sha256"]:
                raise ValueError(f"Incomplete recovery copy: {name}")
        imported = json.loads((bundle / "search_state.json").read_text())
        if imported.get("next_step") != 10 or imported.get("completed_step") != 9:
            raise ValueError("Expected B200's completed step-9 search archive")
        cfg = json.loads((source / "config.json").read_text())
        donor_cfg = json.loads((bundle / "config.json").read_text())
        for key in ("problem", "advantage_mode", "parent_selection", "puct_c",
                    "max_buffer_size", "topk_children_per_parent"):
            if cfg[key] != donor_cfg[key]:
                raise ValueError(f"B200/B300 search settings differ: {key}")
        checkpoint = source / "training_state.pt"
        checkpoint_before = fingerprint(checkpoint)
        payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False, mmap=True)
        if (payload.get("version") != 2 or "reference_reset" in payload or cfg.get("reset", False)
                or cfg["problem"] != "erdos" or cfg["advantage_mode"] != "hinge"):
            raise ValueError("Expected B300's existing fixed-reference Erdős hinge checkpoint")
        adapter = source / payload["adapter_dir"]
        if adapter.parent != source:
            raise ValueError("Expected an adapter inside the B300 run")
        weights = adapter / "adapter_model.safetensors"
        weights_before = fingerprint(weights)
        if not (adapter / "adapter_config.json").is_file():
            raise ValueError("Missing B300 adapter configuration")
        needed = checkpoint.stat().st_size + weights.stat().st_size + sum(
            p.stat().st_size for step in range(9) for p in (source / f"step{step:02d}").rglob("*")
            if p.is_file()) + sum(p.stat().st_size for p in (bundle / "step09").rglob("*") if p.is_file())
        if shutil.disk_usage(destination.parent).free < needed + 1024 ** 3:
            raise RuntimeError(f"Need approximately {needed / 1024 ** 3 + 1:.1f} GiB free for recovery")
        staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.preparing-", dir=destination.parent))
        try:
            # The source run, its checkpoint, and every existing adapter stay intact.
            for step in range(10):
                name = f"step{step:02d}"
                history = (bundle if step == 9 else source) / name
                summary = json.loads((history / f"{name}.summary.json").read_text())
                if summary.get("completed") is not True or summary.get("next_step") != step + 1:
                    raise ValueError(f"Missing completed history for {name}")
                shutil.copytree(history, staging / name)
                append_step_result(staging, step, summary)
            shutil.copy2(source / "config.json", staging / "config.json")
            shutil.copytree(adapter, staging / "adapter_initial")
            receipt = dict(completed_step=9, next_step=10, search_source=imported["source"],
                           learner_source=str(source), learner_completed_step=int(payload["next_step"]) - 1,
                           source_adapter=payload["adapter_dir"], learner_adapter="adapter_initial")
            payload.update(next_step=10, adapter_dir="adapter_initial", sampler=imported["sampler"],
                           hinge_frontier=imported["hinge_frontier"], search_recovery=receipt)
            (staging / "recovery.json").write_text(json.dumps(receipt, indent=2) + "\n")
            print(f"[resume] keeping B300 model/optimizer from step {receipt['learner_completed_step']}; "
                  "restoring B200's complete step-9 archive", flush=True)
            with (staging / "training_state.pt").open("wb") as handle:
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            if fingerprint(checkpoint) != checkpoint_before or fingerprint(weights) != weights_before:
                raise RuntimeError("B300 learner changed while preparing recovery")
            check_run(staging)
            staging.rename(destination)
        except BaseException:
            shutil.rmtree(staging)
            raise
    return 10


def check_run(run):
    import torch
    from search.sampler import make_sampler

    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    if cfg.get("problem") != "erdos" or cfg.get("advantage_mode") != "hinge":
        raise ValueError("Expected the recovered Erdős hinge run")
    saved = torch.load(str(run / "training_state.pt"), map_location="cpu", weights_only=False, mmap=True)
    step = saved["next_step"]
    if type(step) is not int or step < 10:
        raise ValueError(f"Expected completed step 9 or later; checkpoint would restart step {step}")
    summary = json.loads((run / f"step{step - 1:02d}/step{step - 1:02d}.summary.json").read_text())
    recovery = saved.get("search_recovery", {})
    retained_learner = (step == 10 and recovery.get("completed_step") == 9
                        and recovery.get("learner_adapter") == saved["adapter_dir"]
                        and json.loads((run / "recovery.json").read_text()) == recovery)
    if (summary.get("completed") is not True or summary.get("next_step") != step
            or (not retained_learner and summary.get("adapter_dir") != saved["adapter_dir"])):
        raise ValueError("Checkpoint and completed-step summary disagree")
    adapter = run / saved["adapter_dir"]
    if adapter.parent != run or not all((adapter / name).is_file() for name in (
            "adapter_config.json", "adapter_model.safetensors")):
        raise ValueError("Missing matching trained adapter")
    if not saved.get("optimizer", {}).get("state"):
        raise ValueError("Missing saved optimizer state")
    best9 = json.loads((run / "step09/step09.best.json").read_text())
    if best9.get("raw_score") != STEP9_BEST or best9.get("completed_step") != 9:
        raise ValueError("The completed B200 step-9 result is missing")
    sampler = make_sampler(
        parent_selection=cfg["parent_selection"], num_seeds=1, problem_name="erdos",
        puct_c=cfg["puct_c"], max_buffer_size=cfg["max_buffer_size"],
        topk_children=cfg["topk_children_per_parent"],
    )
    sampler.load_state_dict(saved["sampler"])
    best = sampler.best_raw_state(maximize=False)
    if best is None or best.raw_score > STEP9_BEST:
        raise ValueError("Restored search archive lost the completed step-9 best result")
    if step == 10:
        if not any(s.id == best9["state_id"] for s in sampler._states):
            raise ValueError("The step-9 best result is missing from the selectable archive")
        parents = sampler.sample_states(7, step_idx=step)
        if len(parents) != 7 or parents[0].id != best9["state_id"]:
            raise ValueError("Recovered step 10 does not select the expected best parent")
        print(f"[resume] verified parent 0: {parents[0].raw_score:.15f}", flush=True)
    print(f"[resume] verified recovery state; starting step {step} on GPU 6", flush=True)
    return step


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--prepare":
        prepare_run(*sys.argv[2:])
    elif len(sys.argv) == 2:
        check_run(Path(sys.argv[1]).resolve())
    else:
        raise SystemExit("Usage: check-resume10.py RUN_DIR | --prepare B300_RUN B200_RESULTS NEW_RUN")
