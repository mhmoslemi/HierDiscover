#!/usr/bin/env python3
"""Rerun a saved AC2 rollout and admit its verified result to a stopped run."""

import argparse
from dataclasses import asdict
from contextlib import ExitStack
import fcntl
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import uuid

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "2"


def fingerprint(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("rollout", help="Rollout stem relative to the run, without .txt or .meta.json")
    parser.add_argument("--timeout", type=float, default=3650)
    args = parser.parse_args()
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be positive and finite")
    run = args.run_dir.resolve()
    with ExitStack() as locks:
        for name in (".resume.lock", "manual-archive.lock"):
            lock = locks.enter_context((run / name).open("a"))
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        add_candidate(run, args.rollout, args.timeout)


def add_candidate(run, rollout, timeout):
    import torch
    from problems.ac_inequalities import ACInequalities
    from problems.base import ParentContext
    from search.sampler import CONSTRUCTION_LIMITS, State, make_sampler

    checkpoint = run / "training_state.pt"
    original = fingerprint(checkpoint)
    cfg = json.loads((run / "config.json").read_text())
    if cfg.get("problem") != "ac2" or cfg.get("problem_type", "ac2") != "ac2":
        raise ValueError("This command only supports AC2")
    base = (run / rollout).resolve()
    if not base.is_relative_to(run):
        raise ValueError("The rollout must be inside the run directory")
    meta = json.loads(base.with_suffix(".meta.json").read_text())
    response = base.with_suffix(".txt").read_text()
    construction = meta.get("parent_construction")
    if isinstance(construction, str):
        construction = json.loads(construction)
    if not isinstance(construction, list) or not construction:
        raise ValueError("The original parent construction is missing; refusing to change the program's input")
    construction = [float(x) for x in construction]
    if not all(math.isfinite(x) for x in construction):
        raise ValueError("The saved parent construction contains nonfinite values")

    payload = torch.load(str(checkpoint), map_location="cpu", weights_only=False, mmap=True)
    if payload.get("version") not in (1, 2, 3) or not all(
            key in payload for key in ("sampler", "optimizer", "next_step", "adapter_dir")):
        raise ValueError("Unsupported training checkpoint")
    if int(meta["step"]) >= int(payload["next_step"]):
        raise ValueError("Choose a rollout from a completed training step")
    sampler = make_sampler(
        parent_selection=payload["sampler"].get("selection_mode", cfg.get("parent_selection", "puct")),
        num_seeds=1, problem_name="ac2", puct_c=cfg["puct_c"],
        # Recovery adds one result without applying potentially stale launch limits.
        max_buffer_size=len(payload["sampler"]["states"]) + 1, topk_children=0,
    )
    sampler.load_state_dict(payload["sampler"])
    parent = next((state for state in sampler._states if state.id == meta["parent_id"]), None)
    if parent is None:
        raise ValueError("The rollout's original parent is absent from the saved archive; checkpoint unchanged")

    print(f"Running {base.name} on CPU with a {timeout:g}s sandbox limit. Keep the trainer stopped.", flush=True)
    cfg.pop("eval_memory_mb", None)
    problem = ACInequalities(dict(cfg, eval_cpus=2, os_scheduled_cpu_evaluation=True))
    problem.sandbox_max_cpus = 2
    result = problem.compute_reward(
        response, ParentContext(construction=construction, value=meta["parent_value"],
                                raw_score=meta["parent_raw_score"]),
        timeout_s=timeout, memory_limit_bytes=None,
    )
    if not result.valid or result.raw_score is None or not math.isfinite(result.raw_score):
        raise RuntimeError(f"Evaluation failed; checkpoint unchanged: {result.msg}\n{result.stdout}")
    values = [float(x) for x in result.construction]
    low, high = CONSTRUCTION_LIMITS["ac2"]
    print(f"Verified AC2 value: {result.raw_score:.12f}; length: {len(values):,}; "
          f"original value: {meta.get('raw_score')}", flush=True)
    if not low <= len(values) <= high:
        raise ValueError(f"Length is outside the archive range {low}–{high}; checkpoint unchanged")
    duplicate = next((state for state in sampler._states if state.construction == values), None)
    if duplicate is not None:
        print(f"This construction is already in the archive as {duplicate.id}; checkpoint unchanged.", flush=True)
        return

    child = State.make(
        timestep=int(payload["next_step"]) - 1, value=float(result.reward), code=result.code,
        raw_score=float(result.raw_score), construction=values, observation=result.stdout,
        construction_length=len(values),
    )
    sampler.update([(child, parent)], prune=False)
    receipt = run / "manual_candidates" / f"{child.id}.json"
    receipt.parent.mkdir(exist_ok=True)
    receipt.write_text(json.dumps({"source": rollout, "timeout_s": timeout, "state": asdict(child)},
                                  allow_nan=False) + "\n")
    if not any(state.id == child.id for state in sampler._states):
        raise RuntimeError(f"The candidate was pruned by the archive's score/top-k rules; checkpoint unchanged. Result: {receipt}")
    if fingerprint(checkpoint) != original:
        raise RuntimeError(f"The checkpoint changed during evaluation; refusing to overwrite it. Result saved at {receipt}")

    backup = run / f"training_state.before-manual-add-{uuid.uuid4().hex[:12]}.pt"
    os.link(checkpoint, backup)
    if fingerprint(backup) != original:
        raise RuntimeError("The checkpoint changed while backing it up; refusing to overwrite it")
    payload["sampler"] = sampler.state_dict()
    fd, name = tempfile.mkstemp(prefix=".manual-checkpoint-", suffix=".pt", dir=run)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        if fingerprint(checkpoint) != original:
            raise RuntimeError("The checkpoint changed while saving; refusing to overwrite it")
        os.replace(temporary, checkpoint)
    finally:
        temporary.unlink(missing_ok=True)
    print(f"Added node {child.id} to the archive. Resume step: {payload['next_step']}", flush=True)
    print(f"Checkpoint backup: {backup}\nCandidate record: {receipt}", flush=True)


if __name__ == "__main__":
    main()
