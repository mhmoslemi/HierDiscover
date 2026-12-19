"""Run one task YAML several times, varying only the advantage mode and the seed.

Every run has its own GPU, CPU cores, runtime paths and log. All of them send
candidates to one shared evaluator whose workers each own a whole physical
core. The YAML supplies every other setting, including eval_cpus (1 or 2).
"""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import uuid

from config_validation import ADVANTAGE_MODES
from runtime import run_b300_suite as suite

ROOT = suite.ROOT


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--config", required=True, help="Task YAML used by every run.")
    result.add_argument("--runs", required=True,
                        help="Comma-separated MODE:SEED, e.g. hinge:1,hinge:2,entropic:1. "
                             "The seed is also the run directory's triout label.")
    result.add_argument("--gpus", default=None,
                        help="One GPU per run, in --runs order (default: 0,1,2,...).")
    result.add_argument("--workers", type=suite._positive_int, required=True,
                        help="Shared evaluation workers; each owns one whole physical core.")
    result.add_argument("--share-cores", action="store_true",
                        help="Each worker owns one CPU thread instead, so two one-CPU candidates "
                             "run on every physical core. Needs eval_cpus: 1 and an even --workers.")
    result.add_argument("--model-cores-per-run", type=suite._positive_int, default=1,
                        help="Whole physical CPU cores reserved for each run (default: 1).")
    result.add_argument("--coder-model-name", default="/home/mhm/models/gpt-oss-120b")
    result.add_argument("--suite-dir", default=None,
                        help="New directory for the manifest, evaluator state, and console logs.")
    result.add_argument("--runtime-root", default=None,
                        help="Fast runtime parent (default: /dev/shm/ttt-b300-suites when available).")
    result.add_argument("--offload-budget-gib", type=suite._positive, default=None)
    result.add_argument("--model-ram-reserve-gib", type=suite._positive, default=320.0)
    result.add_argument("--eval-ram-per-worker-gib", type=suite._positive, default=1.0)
    result.add_argument("--host-reserve-gib", type=suite._positive, default=128.0)
    result.add_argument("--startup-timeout-s", type=suite._positive, default=120.0)
    result.add_argument("--service-restarts", type=int, default=3)
    result.add_argument("--dry-run", action="store_true",
                        help="Check this host and print the plan; do not create files or start processes.")
    return result


def parse_runs(value):
    runs = []
    for item in value.split(","):
        mode, _, seed = item.strip().partition(":")
        # The seed doubles as TRIOUT, which must be a positive integer.
        if mode not in ADVANTAGE_MODES or not seed.isdigit() or int(seed) < 1:
            raise ValueError(f"--runs entries are MODE:SEED with MODE in {ADVANTAGE_MODES} "
                             f"and a positive integer SEED; got {item!r}")
        runs.append((mode, int(seed)))
    if len(runs) != len(set(runs)):
        raise ValueError("--runs must not repeat a MODE:SEED pair")
    return runs


def build_plan(args, *, allowed_cpus=None, core_groups=None, available_ram_gib=None, inventory=None):
    import yaml
    from config_validation import validate_problem_config
    from evaluation.shared_service import PAIRED_PROBLEMS

    runs = parse_runs(args.runs)
    names = [f"{mode}-s{seed}" for mode, seed in runs]
    path = Path(args.config).expanduser().resolve()
    source = path.read_bytes()
    config = yaml.safe_load(source)
    validate_problem_config(config, source=path, require_complete=True)
    if config["problem"] not in PAIRED_PROBLEMS:
        raise ValueError(f"{path}: the pair evaluator supports {sorted(PAIRED_PROBLEMS)}")
    if config["eval_cpus"] not in (1, 2):
        raise ValueError(f"{path}: eval_cpus must be 1 or 2 for a shared pair worker")
    if args.service_restarts < 0:
        raise ValueError("--service-restarts must be nonnegative")
    gpu_ids = suite.parse_ids(args.gpus) if args.gpus else list(range(len(runs)))
    if len(gpu_ids) != len(runs):
        raise ValueError(f"--gpus must list one GPU per run ({len(runs)})")
    inventory = suite.gpu_inventory() if inventory is None else inventory
    if any(gpu not in inventory for gpu in gpu_ids):
        raise ValueError(f"Requested absent GPUs: {gpu_ids}")
    busy = [gpu for gpu in gpu_ids if inventory[gpu]["total_gib"] - inventory[gpu]["free_gib"] > 1.0]
    if busy:
        raise ValueError(f"GPUs already have more than 1 GiB in use: {busy}; choose idle GPUs")

    if allowed_cpus is None:
        if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
            raise RuntimeError("The suite requires Linux CPU affinity support")
        allowed_cpus = sorted(os.sched_getaffinity(0))
    groups = suite.physical_core_groups(allowed_cpus) if core_groups is None else core_groups
    worker_cpus = 1 if args.share_cores else 2
    if args.share_cores and (config["eval_cpus"] != 1 or args.workers % 2):
        raise ValueError("--share-cores needs eval_cpus: 1 in the YAML and an even --workers")
    # Evaluation always takes whole cores, so a candidate never shares a core
    # with a model job. A worker owns the core, or with --share-cores one of
    # its two threads.
    model_cpus, eval_cpus = suite.allocate_cpus(
        groups, names, args.model_cores_per_run, args.workers * worker_cpus // 2, whole_cores=True)
    if available_ram_gib is None:
        from runtime.host_memory import host_memory_info
        info = host_memory_info()
        if info is None:
            raise RuntimeError("Cannot determine available host RAM")
        available_ram_gib = info["available"] / suite.GIB
    memory = suite.memory_plan(available_ram_gib, len(runs), args.workers,
                               model_reserve=args.model_ram_reserve_gib,
                               eval_reserve=args.eval_ram_per_worker_gib,
                               host_reserve=args.host_reserve_gib,
                               offload_budget=args.offload_budget_gib)

    suite_id = f"b300-suite-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
    suite_dir = Path(args.suite_dir).expanduser().resolve() if args.suite_dir else ROOT / "runs" / suite_id
    if suite_dir.exists():
        raise ValueError(f"Suite directory already exists: {suite_dir}")
    fast_default = Path("/dev/shm/ttt-b300-suites") if os.access("/dev/shm", os.W_OK) else ROOT / ".runtime" / "b300-fast"
    runtime_root = Path(args.runtime_root).expanduser().resolve() if args.runtime_root else fast_default
    socket_path = Path("/tmp") / f"ttt-b300-{hashlib.sha256(str(suite_dir).encode()).hexdigest()[:20]}.sock"

    jobs = {}
    for name, (mode, seed), gpu in zip(names, runs, gpu_ids):
        command = [sys.executable, str(ROOT / "runtime" / "run_supervisor.py"), "--",
                   sys.executable, str(ROOT / "orchestrator.py"), "--config", str(path),
                   "--fused-long-attention", "--coder-model-name", args.coder_model_name,
                   "--hardware-profile", "B300_full_ram",
                   "--evaluation-backend", "shared", "--shared-eval-socket", str(socket_path),
                   "--eval-cpus", str(config["eval_cpus"]),
                   "--advantage-mode", mode, "--seed", str(seed)]
        settings = suite._runtime_environment(name, [gpu], model_cpus[name], suite_id,
                                              runtime_root, suite_dir, memory)
        settings.update(TTT_LAUNCH_ADVANTAGE_DEFAULT=mode, TRIOUT=str(seed))
        jobs[name] = {"config": str(path), "config_sha256": hashlib.sha256(source).hexdigest(),
                      "advantage_mode": mode, "seed": seed,
                      "sandbox_timeout_s": config["sandbox_timeout_s"], "budget_s": config.get("budget_s"),
                      "gpu_ids": [gpu], "cpu_ids": model_cpus[name], "command": command,
                      "coder_model_name": args.coder_model_name, "evaluation_backend": "shared",
                      "evaluation_cpu_ids": eval_cpus, "evaluation_workers": args.workers,
                      "environment": settings, "log": str(suite_dir / f"{name}.log"), "status": "planned"}
    service_command = [sys.executable, "-m", "evaluation.shared_service", "--socket", str(socket_path),
                       "--state-dir", str(suite_dir / "evaluation"),
                       "--cpu-ids", ",".join(map(str, eval_cpus)), "--workers", str(args.workers),
                       "--worker-cpus", str(worker_cpus)]
    return {"version": 1, "suite_id": suite_id, "directory": str(suite_dir),
            "service_restarts": args.service_restarts, "memory": memory, "gpu_inventory": inventory,
            "jobs": jobs, "total_evaluation_workers": args.workers,
            "evaluator": {"socket": str(socket_path), "workers": args.workers, "cpu_ids": eval_cpus,
                          "service_cpu_ids": [], "mode": "pairs", "task_configs": {},
                          "candidate_cpus": config["eval_cpus"], "worker_cpus": worker_cpus,
                          "state_dir": str(suite_dir / "evaluation"),
                          "log": str(suite_dir / "evaluation.log"), "command": service_command}}


def main(argv=None):
    import json

    args = parser().parse_args(argv)
    try:
        plan = build_plan(args)
        print(json.dumps(plan, indent=2), flush=True)
        if args.dry_run:
            return 0
        model_path = Path(args.coder_model_name)
        if model_path.is_absolute() and not model_path.is_dir():
            raise ValueError(f"Checkpoint not found: {model_path}")
        return suite.run_plan(plan, args.startup_timeout_s)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"[suite] {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
