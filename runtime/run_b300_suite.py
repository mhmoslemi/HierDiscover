"""Launch independent discovery jobs with shared and private CPU evaluation pools.

The task YAML files remain authoritative for scientific/training settings.
This module owns only deployment: GPU/CPU assignment, private runtime paths,
host-RAM planning, and the shared evaluator's lifetime.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import uuid

from config_validation import AHC_PROBLEMS, WEIGHTED_EVALUATION_PROBLEMS

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TASKS = ("ac1", "ac2", "hadamard")
TASK_GPUS = {"ac1": "0,1", "ac2": "2,3", "hadamard": "4,5", "rna": "4", "erdos": "6", "ahc039": "7", "ahc058": "7"}
TASK_PROBLEMS = {task: ("denoising" if task == "rna" else task) for task in TASK_GPUS}
GIB = 1024 ** 3


def _positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be a positive finite number")
    return number


def _positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--host", choices=("b200", "b300"),
                        help="Checkpoint and runtime defaults (B200 for weighted scheduling, B300 otherwise).")
    result.add_argument("--tasks", default=",".join(DEFAULT_TASKS),
                        help="Comma-separated tasks: ac1,ac2,hadamard,rna,erdos,ahc039,ahc058 (default: ac1,ac2,hadamard).")
    for task, gpu_ids in TASK_GPUS.items():
        result.add_argument(f"--{task}-config", default=str(ROOT / "configs" / f"{TASK_PROBLEMS[task]}.yaml"))
        result.add_argument(f"--{task}-resume", default=None, metavar="RUN_DIR")
        result.add_argument(f"--{task}-gpus", default=gpu_ids)
    result.add_argument("--workers", type=_positive_int, default=None,
                        help="Worker budget (default: 75); includes RNA's private workers. "
                             "A suite of only AHC tasks gets one whole physical core per worker.")
    result.add_argument("--worker-cpus", type=int, choices=(1, 2), default=2,
                        help="CPUs per shared FIFO worker. 1 pins each candidate to one thread "
                             "on a distinct physical core for AC1, AC2 or Hadamard.")
    result.add_argument("--cpu-budget", type=_positive_int, default=None,
                        help="Total evaluation CPUs for Erdős and one AHC problem, independent of model CPUs.")
    result.add_argument("--rna-workers", type=_positive_int, default=15,
                        help="Private RNA workers, reserving two logical CPUs per worker (default: 15).")
    result.add_argument("--rna-eval-python", default="/home/mhm/unsloth_optical/bin/python",
                        help="RNA evaluation environment on B300; independent of the training Python.")
    result.add_argument("--model-cores-per-run", type=_positive_int, default=6,
                        help="Whole physical CPU cores reserved for each GPU job (default: 6).")
    result.add_argument("--cpu-ids", default=None,
                        help="Optional allowed CPU subset, e.g. 0-191 (Linux affinity still applies).")
    result.add_argument("--model-core-ids", default=None,
                        help="CPUs whose physical cores go to the model jobs first, e.g. a host's "
                             "higher-frequency cores. Keeps timed AHC evaluation on equal cores.")
    result.add_argument("--coder-model-name", default=None,
                        help="Optional checkpoint override; Erdős/AHC otherwise use their YAMLs.")
    result.add_argument("--suite-dir", default=None,
                        help="New directory for the manifest, evaluator state, and task console logs.")
    result.add_argument("--runtime-root", default=None,
                        help="Fast runtime parent (default: /dev/shm/ttt-b300-suites when available).")
    result.add_argument("--offload-budget-gib", type=_positive, default=None,
                        help="Activation-offload cap per run; default divides the planned RAM remainder.")
    result.add_argument("--model-ram-reserve-gib", type=_positive, default=320.0,
                        help="Planning allowance per run for model/optimizer residency (default: 320 GiB).")
    result.add_argument("--eval-ram-per-worker-gib", type=_positive, default=1.0,
                        help="Planning allowance per active evaluator, not a sandbox memory limit.")
    result.add_argument("--host-reserve-gib", type=_positive, default=128.0,
                        help="Host RAM left outside task/evaluation budgets (default: 128 GiB).")
    result.add_argument("--ram-plan-mode", choices=("strict", "runtime"), default="strict",
                        help="Strict checks estimated RAM reservations. Runtime allows a full-suite resume "
                        "with an explicit offload cap, retaining the trainers' live RAM checks.")
    result.add_argument("--startup-timeout-s", type=_positive, default=120.0)
    result.add_argument("--service-restarts", type=int, default=3,
                        help="Maximum evaluator crash restarts with the same durable queue (default: 3).")
    result.add_argument("--dry-run", action="store_true",
                        help="Check this host and print the plan; do not create files or start processes.")
    return result


def parse_ids(value):
    ids = []
    for item in str(value).split(","):
        item = item.strip()
        if not item:
            raise ValueError("CPU/GPU lists must not contain empty entries")
        if "-" in item:
            first, last = map(int, item.split("-", 1))
            if last < first:
                raise ValueError(f"Invalid range: {item}")
            ids.extend(range(first, last + 1))
        else:
            ids.append(int(item))
    if any(value < 0 for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("CPU/GPU lists must contain distinct nonnegative IDs")
    return ids


def physical_core_groups(cpu_ids, topology_root=Path("/sys/devices/system/cpu")):
    """Keep all allowed SMT siblings together and spread reservations over sockets."""
    cores = defaultdict(list)
    for cpu in sorted(cpu_ids):
        directory = Path(topology_root) / f"cpu{cpu}" / "topology"
        try:
            socket = int((directory / "physical_package_id").read_text())
            core = int((directory / "core_id").read_text())
        except (OSError, ValueError) as error:
            raise RuntimeError(f"Cannot read CPU {cpu} topology; cannot isolate model/evaluation cores") from error
        cores[socket, core].append(cpu)
    sockets = defaultdict(list)
    for (socket, _), threads in sorted(cores.items()):
        sockets[socket].append(threads)
    return [group for row in zip_longest(*(sockets[key] for key in sorted(sockets)))
            for group in row if group is not None]


def allocate_cpus(groups, tasks, model_cores, workers, *, cpu_budget=None, whole_cores=False,
                  model_core_ids=(), worker_cpus=2):
    groups = [list(group) for group in groups]
    if model_core_ids:
        preferred = set(model_core_ids)
        if not preferred <= {cpu for group in groups for cpu in group}:
            raise ValueError("--model-core-ids contains CPUs outside the allowed set")
        # Stable: the socket interleaving still alternates these between jobs.
        groups.sort(key=lambda group: not preferred.intersection(group))
        if sum(bool(preferred.intersection(group)) for group in groups) > len(tasks) * model_cores:
            raise ValueError("--model-core-ids names more cores than the model jobs reserve; "
                             "the rest would be used for evaluation. Raise --model-cores-per-run.")
    required_model_cores = len(tasks) * model_cores
    if len(groups) < required_model_cores:
        raise ValueError(f"Need {required_model_cores} physical CPU cores for the GPU jobs")
    # Round robin so each model job receives cores from the socket-balanced list.
    model = {task: [] for task in tasks}
    for index, group in enumerate(groups[:required_model_cores]):
        model[tasks[index % len(tasks)]].extend(group)
    if whole_cores:
        # One worker per physical core, listed as thread, sibling, thread, ...
        # so the service's consecutive pairs never split a core between two
        # timed evaluations.
        cores = [group for group in groups[required_model_cores:] if len(group) == 2][:workers]
        if len(cores) < workers:
            raise ValueError(f"Need {workers} whole two-thread cores for evaluation after reserving model "
                             f"cores; only {len(cores)} remain. Adjust --workers or --model-cores-per-run.")
        return ({task: sorted(cpus) for task, cpus in model.items()},
                [cpu for core in cores for cpu in core])
    if worker_cpus == 1:
        # Pick one allowed thread per core regardless of the host's SMT numbering.
        cores = groups[required_model_cores:]
        if len(cores) < workers:
            raise ValueError(f"Need {workers} distinct physical cores for single-CPU workers "
                             f"after reserving model cores; only {len(cores)} remain.")
        return {task: sorted(cpus) for task, cpus in model.items()}, [core[0] for core in cores[:workers]]
    available = [cpu for group in groups[required_model_cores:] for cpu in group]
    needed = cpu_budget if cpu_budget is not None else workers * 2
    if len(available) < needed:
        raise ValueError(f"Need {needed} distinct logical evaluation CPUs after reserving model cores; "
                         f"only {len(available)} remain. Adjust the evaluation budget or --model-cores-per-run.")
    return {task: sorted(cpus) for task, cpus in model.items()}, sorted(available[:needed])


def partition_evaluation_cpus(groups, cpu_ids, private_workers):
    """Reserve whole cores for RNA so it cannot share SMT siblings with AC."""
    available = set(cpu_ids)
    needed = 2 * private_workers
    private_groups = []
    for group in groups:
        if needed and set(group) <= available and len(group) <= needed:
            private_groups.append(list(group))
            available.difference_update(group)
            needed -= len(group)
    if needed:
        raise ValueError("Cannot reserve RNA's CPU budget without splitting physical cores")
    # With eval_cpus=1, put one thread from each reserved core first. The local
    # worker cap then uses separate cores; spare siblings remain private to RNA.
    private = [cpu for row in zip_longest(*private_groups) for cpu in row if cpu is not None]
    return sorted(available), private


def memory_plan(available_gib, jobs, workers, *, model_reserve, eval_reserve,
                host_reserve, offload_budget=None, mode="strict"):
    if mode not in {"strict", "runtime"}:
        raise ValueError("RAM plan mode must be strict or runtime")
    if mode == "runtime" and offload_budget is None:
        raise ValueError("Runtime RAM planning requires an explicit --offload-budget-gib")
    reserved = jobs * model_reserve + workers * eval_reserve + host_reserve
    remainder = available_gib - reserved
    budget = math.floor(remainder / jobs) if offload_budget is None else float(offload_budget)
    if budget < 64 or (mode == "strict" and jobs * budget > remainder):
        raise ValueError(
            f"RAM plan does not fit: available={available_gib:.1f} GiB, "
            f"model/evaluation/host allowances={reserved:.1f} GiB. "
            "Each run needs at least 64 GiB of planned activation-offload capacity. "
            "Check --model-ram-reserve-gib, --eval-ram-per-worker-gib, "
            "--host-reserve-gib and --offload-budget-gib against this machine.")
    if mode == "runtime" and jobs * budget + host_reserve > available_gib:
        raise ValueError("Available RAM cannot cover the explicit offload caps and host reserve")
    return {"available_gib": available_gib, "model_reserve_per_run_gib": model_reserve,
            "evaluation_reserve_gib": workers * eval_reserve, "host_reserve_gib": host_reserve,
            "activation_offload_per_run_gib": budget,
            "mode": mode,
            "estimates_fit": jobs * budget <= remainder,
            "estimated_shortfall_gib": max(0.0, jobs * budget - remainder),
            "unallocated_gib": max(0.0, remainder - jobs * budget),
            "note": ("Static estimates are advisory; resumed trainers retain live RAM admission and "
                     "allocation retries. This is not proof that peak usage fits."
                     if mode == "runtime" else
                     "Planning estimates, not per-process RAM limits; generated programs can use more.")}


def gpu_inventory():
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.free", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True, timeout=15)
    inventory = {}
    for line in result.stdout.splitlines():
        index, name, total, free = [part.strip() for part in line.split(",", 3)]
        inventory[int(index)] = {"name": name, "total_gib": float(total) / 1024,
                                 "free_gib": float(free) / 1024}
    return inventory


def _runtime_environment(task, gpu_ids, cpus, suite_id, runtime_root, suite_dir, memory, *, host=None):
    host = host or ("b200" if task in WEIGHTED_EVALUATION_PROBLEMS else "b300")
    persistent = ROOT / ".runtime" / f"{host}-suites" / suite_id / task
    fast = Path(runtime_root) / suite_id / task
    # vLLM appends a UUID to TMPDIR for its Unix sockets. The descriptive
    # cache path can exceed sockaddr_un.sun_path even on a short checkout.
    # Give every suite/task a separate, bounded temporary path instead.
    temp_root = Path("/dev/shm") if os.access("/dev/shm", os.W_OK) else Path("/tmp")
    temp_token = hashlib.sha256(f"{suite_dir}/{suite_id}/{task}".encode()).hexdigest()[:20]
    temporary = temp_root / f"ttt-{temp_token}"
    if len(os.fsencode(temporary / str(uuid.UUID(int=0)))) > 107:
        raise ValueError("Temporary directory is too long for vLLM Unix sockets")
    settings = {
        "AVAILABLE_GPUS": ",".join(map(str, gpu_ids)),
        "CUDA_VISIBLE_DEVICES": ",".join(map(str, gpu_ids)),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "TTT_LAUNCH_ADVANTAGE_DEFAULT": "hinge",
        "TRIOUT": str({"ac1": 100, "ac2": 101, "hadamard": 102, "rna": 103, "erdos": 104, "ahc039": 105, "ahc058": 106}.get(task, 1)),
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE", "1"),
        "PYTORCH_CUDA_ALLOC_CONF": os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
        "TTT_FAST_RUNTIME_DIR": str(fast), "TMPDIR": str(temporary),
        "XDG_CACHE_HOME": str(persistent / "cache"),
        "XDG_CONFIG_HOME": str(persistent / "config"),
        "XDG_DATA_HOME": str(persistent / "data"), "XDG_STATE_HOME": str(persistent / "state"),
        "HF_HOME": str(persistent / "cache" / "huggingface"),
        "VLLM_CACHE_ROOT": str(fast / "vllm"),
        "TORCHINDUCTOR_CACHE_DIR": str(fast / "torchinductor"),
        "TRITON_CACHE_DIR": str(fast / "triton"),
        "TORCH_EXTENSIONS_DIR": str(fast / "torch_extensions"),
        "CUDA_CACHE_PATH": str(fast / "cuda"),
        "FLASHINFER_WORKSPACE_BASE": str(fast / "flashinfer"),
        "MPLCONFIGDIR": str(persistent / "cache" / "matplotlib"),
        "TTT_ACTIVATION_OFFLOAD_BUDGET_GIB": str(memory["activation_offload_per_run_gib"]),
        "TTT_SUITE_RUN_FILE": str(Path(suite_dir) / f"{task}.run_dir"),
        "PYTHONUNBUFFERED": "1",
    }
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
        settings[key] = str(max(1, len(cpus) // len(gpu_ids)))
    if task == "rna":
        settings["OPENPROBLEMS_CACHE_DIR"] = os.environ.get(
            "OPENPROBLEMS_CACHE_DIR", "/home/mhm/software/optical-denoising/data/openproblems_cache")
    return settings


def build_plan(args, *, allowed_cpus=None, core_groups=None, available_ram_gib=None,
               inventory=None, suite_id=None):
    import yaml
    from config_validation import validate_problem_config

    tasks = [task.strip() for task in args.tasks.split(",")]
    if not tasks or len(tasks) != len(set(tasks)) or any(task not in TASK_GPUS for task in tasks):
        raise ValueError(f"--tasks must contain distinct choices from {','.join(TASK_GPUS)}")
    weighted = args.cpu_budget is not None
    if args.worker_cpus == 1 and (weighted or not set(tasks) <= set(DEFAULT_TASKS)):
        raise ValueError("--worker-cpus 1 requires a FIFO suite of AC1, AC2 or Hadamard tasks")
    # A suite of only AHC tasks shares one FIFO of whole-core pair workers.
    ahc_pairs = not weighted and set(tasks) <= AHC_PROBLEMS
    if weighted and args.cpu_budget < 2:
        raise ValueError("--cpu-budget must provide at least two evaluation CPUs")
    if weighted and (set(tasks) - WEIGHTED_EVALUATION_PROBLEMS or args.workers is not None):
        raise ValueError("--cpu-budget is for Erdős/AHC and cannot be combined with --workers")
    if set(tasks) & WEIGHTED_EVALUATION_PROBLEMS and not weighted and not ahc_pairs:
        raise ValueError("Erdős/AHC require --cpu-budget, e.g. --cpu-budget 200 "
                         "(a suite of only AHC tasks uses --workers)")
    if weighted:
        from evaluation.weighted_queue import select_ahc_problem
        select_ahc_problem(tasks)
    if args.service_restarts < 0:
        raise ValueError("--service-restarts must be nonnegative")
    if args.ram_plan_mode == "runtime" and any(not getattr(args, f"{task}_resume") for task in tasks):
        raise ValueError("--ram-plan-mode runtime requires --TASK-resume for every selected task")
    if allowed_cpus is None:
        if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
            raise RuntimeError("The suite requires Linux CPU affinity support")
        allowed_cpus = sorted(os.sched_getaffinity(0))
    cpu_ids = parse_ids(args.cpu_ids) if args.cpu_ids else sorted(allowed_cpus)
    if not set(cpu_ids) <= set(allowed_cpus):
        raise ValueError("--cpu-ids contains CPUs outside this process's allowed affinity")
    groups = physical_core_groups(cpu_ids) if core_groups is None else core_groups
    private_workers = args.rna_workers if "rna" in tasks else 0
    shared_tasks = [task for task in tasks if task != "rna"]
    worker_budget = args.cpu_budget if weighted else (args.workers or 75)
    shared_workers = worker_budget - private_workers if shared_tasks else 0
    if private_workers > worker_budget or (shared_tasks and shared_workers < 1):
        raise ValueError("--workers must cover RNA's private workers and at least one worker for shared tasks")
    total_workers = private_workers + shared_workers
    model_cpus, eval_cpus = allocate_cpus(
        groups, tasks, args.model_cores_per_run, total_workers, cpu_budget=args.cpu_budget,
        whole_cores=ahc_pairs, model_core_ids=parse_ids(args.model_core_ids) if args.model_core_ids else (),
        worker_cpus=args.worker_cpus)
    rna_cpus = []
    if not ahc_pairs:  # Sorting here would break the thread/sibling pairing.
        eval_cpus, rna_cpus = partition_evaluation_cpus(groups, eval_cpus, private_workers)
    if available_ram_gib is None:
        from runtime.host_memory import host_memory_info
        info = host_memory_info()
        if info is None:
            raise RuntimeError("Cannot determine available host RAM")
        available_ram_gib = info["available"] / GIB
    memory = memory_plan(available_ram_gib, len(tasks), total_workers,
                         model_reserve=args.model_ram_reserve_gib,
                         eval_reserve=args.eval_ram_per_worker_gib,
                         host_reserve=args.host_reserve_gib,
                         offload_budget=args.offload_budget_gib,
                         mode=args.ram_plan_mode)
    inventory = gpu_inventory() if inventory is None else inventory
    family = args.host or ("b200" if weighted else "b300")
    suite_id = suite_id or f"{family}-suite-{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}"
    suite_dir = Path(args.suite_dir).expanduser().resolve() if args.suite_dir else ROOT / "runs" / suite_id
    if suite_dir.exists():
        raise ValueError(f"Suite directory already exists: {suite_dir}; use a new directory and --TASK-resume")
    fast_default = Path(f"/dev/shm/ttt-{family}-suites") if os.access("/dev/shm", os.W_OK) else ROOT / ".runtime" / f"{family}-fast"
    runtime_root = Path(args.runtime_root).expanduser().resolve() if args.runtime_root else fast_default
    # Unix socket paths are short even when the repository or suite directory is long.
    socket_path = Path("/tmp") / f"ttt-{family}-{hashlib.sha256(str(suite_dir).encode()).hexdigest()[:20]}.sock"
    jobs = {}
    task_configs = {}
    used_gpus = set()
    for task in tasks:
        path = Path(getattr(args, f"{task}_config")).expanduser().resolve()
        source = path.read_bytes()
        config = yaml.safe_load(source)
        validate_problem_config(config, source=path, require_complete=True)
        if config.get("problem") != TASK_PROBLEMS[task] or (task in {"ac1", "ac2"} and config.get("problem_type") != task):
            raise ValueError(f"{path} must select {task}")
        gpu_ids = parse_ids(getattr(args, f"{task}_gpus"))
        expected_gpus = 1 if task == "rna" or task in WEIGHTED_EVALUATION_PROBLEMS else 2
        if ahc_pairs:
            if config["eval_cpus"] != 2:
                raise ValueError(f"{task} YAML must use eval_cpus=2 for whole-core pair workers")
        elif len(gpu_ids) != expected_gpus:
            raise ValueError(f"{task} requires exactly {expected_gpus} GPU(s)")
        if used_gpus.intersection(gpu_ids):
            raise ValueError("GPU assignments overlap between tasks")
        used_gpus.update(gpu_ids)
        if any(gpu not in inventory for gpu in gpu_ids):
            raise ValueError(f"{task} requested absent GPUs: {gpu_ids}")
        busy = [gpu for gpu in gpu_ids if inventory[gpu]["total_gib"] - inventory[gpu]["free_gib"] > 1.0]
        if busy:
            raise ValueError(f"{task} GPUs already have more than 1 GiB in use: {busy}; choose idle GPUs")
        command = [sys.executable, str(ROOT / "runtime" / "run_supervisor.py"), "--",
                   sys.executable, str(ROOT / "orchestrator.py"), "--config", str(path),
                   "--fused-long-attention"]
        model_name = args.coder_model_name or (
            config["coder_model_name"] if family == "b200" else "/home/mhm/models/gpt-oss-120b")
        if family == "b300" or args.coder_model_name:
            command.extend(["--coder-model-name", model_name])
        if not weighted:
            command.extend(["--hardware-profile", f"{family.upper()}_full_ram"])
        if args.worker_cpus == 1:
            command.extend(["--eval-cpus", "1"])
        capacity = shared_workers
        if weighted:
            from evaluation.weighted_queue import EXECUTION_KEYS, ahc_admission
            expected_cpus = 2 if task == "erdos" else 1
            if task == "erdos" and config["eval_cpus"] != expected_cpus:
                raise ValueError(f"{task} YAML must use eval_cpus={expected_cpus}")
            task_configs[task] = {key: config[key] for key in EXECUTION_KEYS}
            if task in AHC_PROBLEMS:
                # This suite leases one CPU per case. The YAML's two-CPU value
                # belongs to standalone runs and to whole-core pair workers.
                task_configs[task]["eval_cpus"] = expected_cpus
                command.extend(["--eval-cpus", str(expected_cpus)])
            capacity = min(config["local_eval_workers"], len(eval_cpus) // expected_cpus)
            if task in AHC_PROBLEMS:
                task_configs[task]["eval_python"] = os.path.abspath(os.path.join(
                    ROOT, os.path.expandvars(os.path.expanduser(config["eval_python"]))))
                floor = ahc_admission(len(eval_cpus), config)
                if "erdos" in tasks and len(eval_cpus) < floor + 2:
                    raise ValueError("CPU budget must fit AHC's minimum allowance and one two-CPU Erdős evaluation")
                capacity = min(capacity, 4, len(eval_cpus) // floor, 1 + math.ceil(len(eval_cpus) / 150))
        if task == "rna":
            command.extend(["--evaluation-backend", "local", "--local-eval-workers", str(private_workers),
                            "--eval-cpus", "1", "--eval-python", args.rna_eval_python])
        else:
            command.extend(["--evaluation-backend", "shared", "--shared-eval-socket", str(socket_path)])
        resume = getattr(args, f"{task}_resume")
        if resume:
            resume_path = Path(resume).expanduser().resolve()
            if not (resume_path / "config.json").is_file():
                raise ValueError(f"Missing resume configuration: {resume_path / 'config.json'}")
            saved = json.loads((resume_path / "config.json").read_text())
            if saved.get("problem") != TASK_PROBLEMS[task]:
                raise ValueError(f"{task} resume directory belongs to {saved.get('problem')!r}")
            if task == "rna" and saved.get("dataset", "ttt") != config.get("dataset", "ttt"):
                raise ValueError("RNA resume YAML must use the saved run's dataset")
            command.extend(["--resume", str(resume_path)])
        settings = _runtime_environment(task, gpu_ids, model_cpus[task], suite_id, runtime_root, suite_dir, memory,
                                        host=args.host)
        if task == "rna":
            settings["TTT_DEDICATED_EVAL_CPU_IDS"] = ",".join(map(str, rna_cpus))
        jobs[task] = {"config": str(path), "config_sha256": hashlib.sha256(source).hexdigest(),
                      "sandbox_timeout_s": config["sandbox_timeout_s"], "budget_s": config.get("budget_s"),
                      "gpu_ids": gpu_ids, "cpu_ids": model_cpus[task], "command": command,
                      "coder_model_name": model_name,
                      "evaluation_backend": "local" if task == "rna" else "shared",
                      "evaluation_cpu_ids": rna_cpus if task == "rna" else eval_cpus,
                      "evaluation_workers": private_workers if task == "rna" else capacity,
                      "environment": settings, "log": str(suite_dir / f"{task}.log"), "status": "planned"}
    if weighted:
        shared_workers = total_workers = sum(job["evaluation_workers"] for job in jobs.values())
    service_command = [sys.executable, "-m", "evaluation.shared_service", "--socket", str(socket_path),
                       "--state-dir", str(suite_dir / "evaluation"), "--cpu-ids", ",".join(map(str, eval_cpus))]
    # Keep broker traffic off dedicated evaluation cores.
    service_cpus = (sorted(cpu for cpus in model_cpus.values() for cpu in cpus)
                    if ahc_pairs or args.worker_cpus == 1 else [])
    if weighted:
        service_command.extend(["--cpu-budget", str(args.cpu_budget), "--task-configs", str(suite_dir / "evaluation-configs.json")])
    else:
        service_command.extend(["--workers", str(shared_workers)])
        if args.worker_cpus == 1:
            service_command.extend(["--worker-cpus", "1"])
        if service_cpus:
            service_command.extend(["--service-cpu-ids", ",".join(map(str, service_cpus))])
    return {"version": 1, "suite_id": suite_id, "directory": str(suite_dir),
            "service_restarts": args.service_restarts,
            "memory": memory, "gpu_inventory": inventory, "jobs": jobs,
            "total_evaluation_workers": total_workers,
            "evaluator": {"socket": str(socket_path), "workers": shared_workers, "cpu_ids": eval_cpus,
                          "worker_cpus": None if weighted else args.worker_cpus,
                          "service_cpu_ids": service_cpus,
                          "mode": "weighted" if weighted else "pairs", "task_configs": task_configs,
                          "state_dir": str(suite_dir / "evaluation"),
                          "log": str(suite_dir / "evaluation.log"),
                          "command": service_command} if shared_tasks else None}


def _write_manifest(plan):
    path = Path(plan["directory"]) / "manifest.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(plan, indent=2) + "\n")
    temporary.replace(path)


def _job_environment(settings):
    # Never inherit another supervisor's launch snapshot or restart controls.
    environment = {key: value for key, value in os.environ.items()
                   if not key.startswith("TTT_SUPERVISOR_") and key not in {
                       "TTT_LOCAL_EVAL_CPU_IDS", "TTT_DEDICATED_EVAL_CPU_IDS",
                       "TTT_EVALUATION_GPU_ID", "TTT_TRAINING_GPU_ID", "TTT_TRAINING_GPU_IDS",
                       "TTT_CPU_BROKER_SOCKET", "TTT_SHARED_AHC_SOCKET", "TTT_SHARED_JOB_TOKEN",
                       "TTT_AHC_OWNER", "TTT_AHC_JOB_TOKEN"}}
    environment.update(settings)
    return environment


def _spawn(command, cpus, environment, log):
    # This launcher has no threads. Affinity is installed before Python/model imports.
    return subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True, preexec_fn=lambda: os.sched_setaffinity(0, set(cpus)))


def _descendant_groups(pid):
    parents = defaultdict(list)
    groups = {}
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = path.read_text().rsplit(")", 1)[1].split()
            process = int(path.parent.name)
            parents[int(fields[1])].append(process)
            groups[process] = int(fields[2])
        except (OSError, ValueError, IndexError):
            continue
    pending, owned = [pid], set()
    while pending:
        process = pending.pop()
        if process in groups:
            owned.add(groups[process])
        pending.extend(parents[process])
    owned.discard(os.getpgrp())
    return owned


def _stop_processes(processes, grace_s=30):
    owned_groups = set()
    for process in processes:
        if process.poll() is None:
            owned_groups.update(_descendant_groups(process.pid))
            try:
                process.send_signal(signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + grace_s
    while any(process.poll() is None for process in processes) and time.monotonic() < deadline:
        time.sleep(0.1)
    # Supervisors forward TERM to trainers. Reap private descendant groups too,
    # including vLLM workers and sandbox groups whose parent exited first.
    for group in owned_groups:
        try:
            os.killpg(group, signal.SIGKILL)
        except ProcessLookupError:
            pass
    for process in processes:
        if process.poll() is None:
            process.kill()
        process.wait()


def _cancel_job(plan, task):
    """Retire queued work only when this job's supervisor actually exits."""
    from evaluation.shared_client import rpc

    job = plan["jobs"][task]
    if job.get("evaluation_backend", "shared") != "shared":
        job["evaluations_retired"] = True
        return
    if plan["evaluator"].get("mode") == "weighted":
        rpc(plan["evaluator"]["socket"], {"action": "retire_task", "problem": task})
    run_file = Path(job["environment"]["TTT_SUITE_RUN_FILE"])
    if run_file.is_file():
        job["run_dir"] = run_file.read_text().strip()
    if not job.get("run_dir"):
        return
    identity_path = Path(job["run_dir"]) / "shared_eval" / "identity.json"
    if not identity_path.is_file():
        return
    identity = json.loads(identity_path.read_text())
    # A job that failed before connecting must not cancel an unrelated old service.
    if identity.get("socket") != plan["evaluator"]["socket"]:
        return
    rpc(plan["evaluator"]["socket"], {"action": "cancel", "namespace": identity["namespace"]})
    job["evaluations_retired"] = True


def run_plan(plan, startup_timeout_s):
    from evaluation.shared_client import service_status

    directory = Path(plan["directory"])
    directory.mkdir(parents=True, exist_ok=False)
    logs, children = [], {}
    service = None
    stopping = False
    exit_code = 0

    def stop(signum, _frame):
        nonlocal stopping, exit_code
        stopping, exit_code = True, 128 + signum

    previous = {signum: signal.signal(signum, stop) for signum in (signal.SIGINT, signal.SIGTERM)}

    def start_service(evaluation, environment, log):
        nonlocal service
        service = _spawn(evaluation["command"],
                         evaluation["cpu_ids"] + evaluation.get("service_cpu_ids", []), environment, log)
        evaluation["pid"] = service.pid
        evaluation["status"] = "starting"
        _write_manifest(plan)
        deadline = time.monotonic() + startup_timeout_s
        while not stopping:
            if service.poll() is not None:
                raise RuntimeError(f"Shared evaluator exited during startup; see {evaluation['log']}")
            try:
                status = service_status(evaluation["socket"])
                if status["workers"] != evaluation["workers"] or status["cpu_count"] != len(evaluation["cpu_ids"]):
                    raise RuntimeError("Shared evaluator capacity differs from the launch plan")
                evaluation["status"] = "ready"
                return
            except (OSError, TimeoutError):
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"Shared evaluator did not become ready; see {evaluation['log']}")
                time.sleep(0.2)

    try:
        _write_manifest(plan)
        evaluation = plan["evaluator"]
        if evaluation is not None:
            if evaluation.get("mode") == "weighted":
                (directory / "evaluation-configs.json").write_text(
                    json.dumps(evaluation["task_configs"], indent=2) + "\n")
            service_log = open(evaluation["log"], "a", buffering=1)
            logs.append(service_log)
            service_tmp = directory / "evaluation-tmp"
            service_tmp.mkdir()
            service_env = _job_environment({"CUDA_VISIBLE_DEVICES": "", "HIP_VISIBLE_DEVICES": "",
                                            "ROCR_VISIBLE_DEVICES": "", "TMPDIR": str(service_tmp),
                                            "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "2",
                                            "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
            start_service(evaluation, service_env, service_log)
        if stopping:
            return exit_code
        for task, job in plan["jobs"].items():
            if stopping:
                break
            for key in ("TTT_FAST_RUNTIME_DIR", "TMPDIR", "XDG_CACHE_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME",
                        "XDG_STATE_HOME", "HF_HOME", "VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
                        "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH", "FLASHINFER_WORKSPACE_BASE", "MPLCONFIGDIR"):
                Path(job["environment"][key]).mkdir(parents=True, exist_ok=True)
            log = open(job["log"], "a", buffering=1)
            logs.append(log)
            process = _spawn(job["command"], job["cpu_ids"], _job_environment(job["environment"]), log)
            children[task] = process
            job.update(pid=process.pid, status="running")
            print(f"[suite] {task}: GPUs {job['gpu_ids']}; log {job['log']}", flush=True)
        if evaluation is not None:
            capacity = (f"{len(evaluation['cpu_ids'])} evaluation CPUs, weighted Erdős/AHC scheduling"
                        if evaluation.get("mode") == "weighted" else f"{evaluation['workers']} workers")
            print(f"[suite] Shared evaluator: {capacity}", flush=True)
        if "rna" in plan["jobs"]:
            rna = plan["jobs"]["rna"]
            print(f"[suite] RNA private evaluator: {rna['evaluation_workers']} workers; "
                  f"{len(rna['evaluation_cpu_ids'])} reserved CPUs", flush=True)
        print(f"[suite] manifest {directory / 'manifest.json'}", flush=True)
        _write_manifest(plan)
        restarts = 0
        while children and not stopping:
            if service is not None and service.poll() is not None:
                if restarts >= plan["service_restarts"]:
                    raise RuntimeError(f"Shared evaluator exhausted its restart limit. See {evaluation['log']}")
                restarts += 1
                evaluation["restarts"] = restarts
                print(f"[suite] Evaluator exited; restarting its saved queue ({restarts}/{plan['service_restarts']})", flush=True)
                start_service(evaluation, service_env, service_log)
            for task, process in list(children.items()):
                job = plan["jobs"][task]
                run_file = Path(job["environment"]["TTT_SUITE_RUN_FILE"])
                if run_file.is_file():
                    job["run_dir"] = run_file.read_text().strip()
                code = process.poll()
                if code is not None:
                    job.update(status="finished" if code == 0 else "failed", returncode=code)
                    exit_code = exit_code or (0 if code == 0 else 1)
                    children.pop(task)
                    print(f"[suite] {task} exited ({code}); other jobs continue", flush=True)
            for task, job in plan["jobs"].items():
                if job["status"] in {"finished", "failed"} and not job.get("evaluations_retired"):
                    try:
                        _cancel_job(plan, task)
                    except (OSError, TimeoutError) as error:
                        print(f"[suite] {task}: evaluator cancellation will retry: {error}", flush=True)
            _write_manifest(plan)
            if children:
                time.sleep(1)
        return exit_code
    finally:
        # Keep the evaluator alive while clients shut down their own jobs.
        cleanup_errors = []
        try:
            _stop_processes(list(children.values()))
        except Exception as error:
            cleanup_errors.append(str(error))
        for task in children:
            plan["jobs"][task]["status"] = "stopped"
        for task in plan["jobs"]:
            try:
                _cancel_job(plan, task)
            except (OSError, ValueError, RuntimeError) as error:
                print(f"[suite] {task}: could not retire queued evaluations: {error}", file=sys.stderr, flush=True)
        if service is not None:
            try:
                _stop_processes([service])
            except Exception as error:
                cleanup_errors.append(str(error))
            plan["evaluator"]["status"] = "stopped"
        # The broker might have been SIGKILLed before its own cleanup. Its
        # durable job tokens identify sandbox trees without broad process kills.
        from evaluation.shared_service import reap_service_jobs
        if plan["evaluator"] is not None:
            try:
                reap_service_jobs(plan["evaluator"]["state_dir"])
            except Exception as error:
                cleanup_errors.append(str(error))
        if cleanup_errors:
            plan["cleanup_errors"] = cleanup_errors
        try:
            _write_manifest(plan)
        except OSError as error:
            cleanup_errors.append(str(error))
        for log in logs:
            log.close()
        for signum, handler in previous.items():
            signal.signal(signum, handler)
        if cleanup_errors:
            raise RuntimeError("Suite cleanup needs attention: " + "; ".join(cleanup_errors))


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        plan = build_plan(args)
        print(json.dumps(plan, indent=2), flush=True)
        if args.dry_run:
            return 0
        for job in plan["jobs"].values():
            model_path = Path(job["coder_model_name"])
            if model_path.is_absolute() and not model_path.is_dir():
                raise ValueError(f"Checkpoint not found: {model_path}")
        if plan["evaluator"] is not None and plan["evaluator"]["mode"] == "pairs":
            import yaml
            from evaluation.ahc import check_environment
            for task, job in plan["jobs"].items():
                if task in AHC_PROBLEMS:
                    # Find a missing cache or compiler before any model loads.
                    check_environment(yaml.safe_load(Path(job["config"]).read_text())["eval_python"], task)
        return run_plan(plan, args.startup_timeout_s)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"[suite] {error}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
