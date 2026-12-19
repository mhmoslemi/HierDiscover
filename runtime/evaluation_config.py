"""Resolve YAML resource routing and the existing single-cluster CLI."""

import math
from pathlib import Path

from config_validation import SHARED_EVALUATION_PROBLEMS, WEIGHTED_EVALUATION_PROBLEMS, normalize_evaluation


def configure_evaluation(merged, yaml_config, saved, args, resume_dir):
    from evaluation.nibi import DEFAULT_JOBS

    for key in list(merged):
        if key.startswith(("vulcan", "nibi", "shared_eval_")) or key == "evaluation_remotes":
            merged.pop(key)

    # Explicit CLI selection wins; otherwise use the current YAML resources.
    backend = args.evaluation_backend
    shared_socket = getattr(args, "shared_eval_socket", None)
    if backend == "shared":
        if merged["problem"] not in SHARED_EVALUATION_PROBLEMS:
            raise ValueError(f"Shared evaluation supports {sorted(SHARED_EVALUATION_PROBLEMS)}")
        problem_type = getattr(args, "problem_type", None) or merged.get("problem_type")
        if merged["problem"] in {"ac1", "ac2"} and problem_type != merged["problem"]:
            raise ValueError("Shared AC evaluation requires problem_type to match problem")
        if not isinstance(shared_socket, str) or not shared_socket.strip():
            raise ValueError("--evaluation-backend shared requires --shared-eval-socket PATH")
        if getattr(args, "finish_pending_step", False):
            raise ValueError("Shared evaluation does not support --finish-pending-step; use ordinary --resume")
        # This launch explicitly delegates all evaluation to the service. The
        # normal YAML resource schema remains unchanged for standalone runs.
        merged["evaluation"] = {"local": False, "nibi": [], "vulcan": []}
        merged["evaluation_backend"] = "shared"
        merged["shared_eval_socket"] = str(Path(shared_socket).expanduser().resolve())
        if merged["problem"] in WEIGHTED_EVALUATION_PROBLEMS:
            # AHC: 2 = one whole-core pair worker per candidate (upstream's two
            # CPUs per case); 1 = single-CPU case leases in the weighted suite.
            # The service rejects the value that does not match its own mode.
            allowed = (2,) if merged["problem"] == "erdos" else (1, 2)
            if merged.get("eval_cpus") not in allowed:
                raise ValueError(f"Shared {merged['problem']} evaluation requires eval_cpus in {allowed}")
            print("[config] shared CPU budget: YAML execution limits and candidate caps retained")
        else:
            # Two CPUs unless the launch asks for one with --eval-cpus 1. A one-CPU
            # candidate is pinned to one thread; the suite decides whether the
            # core's other thread stays idle or runs another candidate.
            merged["eval_cpus"] = 1 if getattr(args, "eval_cpus", None) == 1 else 2
            merged["reward_workers"] = 1
            merged["local_eval_workers"] = None
            print(f"[config] shared evaluation: {merged['eval_cpus']} CPU(s) per candidate; "
                  "local_eval_workers is ignored")
        return
    if shared_socket is not None:
        raise ValueError("--shared-eval-socket requires --evaluation-backend shared")
    if (backend is None and "evaluation" not in yaml_config
            and saved.get("evaluation_backend") in ("nibi", "vulcan")):
        backend = saved["evaluation_backend"]
    if backend is not None:
        resources = {"local": backend == "local", "nibi": [], "vulcan": []}
        if backend != "local":
            jobs = getattr(args, f"{backend}_jobs")
            if jobs is None and backend == "vulcan":
                jobs = args.nibi_jobs  # Older Vulcan commands used the Nibi aliases.
            if jobs is None and "evaluation" in yaml_config:
                selected = normalize_evaluation(yaml_config["evaluation"])
                if selected[backend]:
                    jobs = ",".join(selected[backend])
            if jobs is None:
                jobs = (saved.get("nibi_jobs") if saved.get("evaluation_backend") == backend else None)
            if jobs is None:
                jobs = DEFAULT_JOBS if backend == "nibi" else "2734895"
            resources[backend] = jobs.split(",")
    else:
        fallback = {"local": True, "nibi": [], "vulcan": []}
        # A saved shared run has all ordinary resources disabled. It must not
        # keep that launch-only choice when started without the service.
        if saved.get("evaluation_backend") != "shared":
            fallback = saved.get("evaluation", fallback)
        resources = dict(yaml_config.get("evaluation", fallback))
        for name in ("nibi", "vulcan"):
            jobs = getattr(args, f"{name}_jobs", None)
            if jobs is not None:
                resources[name] = jobs.split(",") if jobs else []
    resources = normalize_evaluation(resources)
    merged["evaluation"] = resources
    merged["evaluation_backend"] = backend or ("mixed" if resources["nibi"] or resources["vulcan"] else "local")

    remotes = {}
    for name in ("nibi", "vulcan"):
        if not resources[name]:
            continue
        increase_nibi_memory = name == "nibi"
        settings = {
            "nibi_host": name.capitalize(),
            "nibi_python": "/home/mmoslem3/scratch/unsloth_env/bin/python",
            "nibi_root": "/home/mmoslem3/scratch/" + (
                "hierdiscover-evaluation" if name == "nibi" else "hierdiscover-vulcan"),
            "nibi_memory_mb": (20480 if increase_nibi_memory else
                               12288 if merged["problem"] == "optical_fiber" else 2048),
            "nibi_outage_s": 300,
        }
        previous = saved.get("evaluation_remotes", {}).get(name, {})
        if saved.get("evaluation_backend") == name:
            previous = saved
        for key, default in settings.items():
            suffix = key.removeprefix("nibi_")
            value = getattr(args, f"{name}_{suffix}", None)
            if value is None and (suffix in ("memory_mb", "outage_s") or backend == "vulcan"):
                value = getattr(args, key, None)
            if value is None:
                # Apply the current Nibi memory default on resume instead of a saved cap.
                value = default if increase_nibi_memory and key == "nibi_memory_mb" else previous.get(key, default)
            settings[key] = value
        settings["nibi_jobs"] = ",".join(resources[name])
        if (settings["nibi_memory_mb"] < 512 or not math.isfinite(settings["nibi_outage_s"])
                or settings["nibi_outage_s"] <= 0):
            raise ValueError("Remote evaluation needs at least 512 MiB per task and a positive finite outage interval")
        remotes[name] = settings
    if remotes:
        merged["evaluation_remotes"] = remotes
    if backend in ("nibi", "vulcan"):
        merged.update(remotes[backend])
