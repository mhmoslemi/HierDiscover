"""Resolve YAML resource routing and the existing single-cluster CLI."""

import math

from config_validation import normalize_evaluation


def configure_evaluation(merged, yaml_config, saved, args, resume_dir):
    from evaluation.nibi import DEFAULT_JOBS

    if resume_dir is not None and (resume_dir / ".remote_step_restart.json").exists():
        raise ValueError("Unfinished-step recovery is in progress; rerun "
                         "python3 run-commands/restart-unfinished-step.py with this run directory first")

    for key in list(merged):
        if key.startswith(("vulcan", "nibi")) or key == "evaluation_remotes":
            merged.pop(key)

    # Existing single-cluster launches keep their CLI and saved-run semantics.
    backend = args.evaluation_backend
    if backend is None and saved.get("evaluation_backend") in ("nibi", "vulcan"):
        backend = saved["evaluation_backend"]
    if backend is not None:
        resources = {"local": backend == "local", "nibi": [], "vulcan": []}
        if backend != "local":
            jobs = getattr(args, f"{backend}_jobs")
            if jobs is None and backend == "vulcan":
                jobs = args.nibi_jobs  # Older Vulcan commands used the Nibi aliases.
            if jobs is None and "evaluation" in yaml_config:
                selected = normalize_evaluation(yaml_config["evaluation"])
                other = "vulcan" if backend == "nibi" else "nibi"
                if (args.evaluation_backend is None
                        and (selected["local"] or selected[other] or not selected[backend])):
                    raise ValueError(
                        f"This saved single-cluster run uses {backend}; change its YAML job list "
                        f"with local: false and {other}: []")
                if selected[backend]:
                    jobs = ",".join(selected[backend])
            if jobs is None:
                jobs = (saved.get("nibi_jobs") if saved.get("evaluation_backend") == backend else None)
            if jobs is None:
                jobs = DEFAULT_JOBS if backend == "nibi" else "2734895"
            resources[backend] = jobs.split(",")
    else:
        resources = dict(yaml_config.get("evaluation", saved.get("evaluation", {
            "local": True, "nibi": [], "vulcan": []})))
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
        settings = {
            "nibi_host": name.capitalize(),
            "nibi_python": "/home/mmoslem3/scratch/unsloth_env/bin/python",
            "nibi_root": "/home/mmoslem3/scratch/" + (
                "hierdiscover-evaluation" if name == "nibi" else "hierdiscover-vulcan"),
            "nibi_memory_mb": 2048, "nibi_outage_s": 300,
        }
        previous = saved.get("evaluation_remotes", {}).get(name, {})
        if saved.get("evaluation_backend") == name:
            previous = saved
        for key, default in settings.items():
            suffix = key.removeprefix("nibi_")
            value = getattr(args, f"{name}_{suffix}", None)
            if value is None and (suffix in ("memory_mb", "outage_s") or backend == "vulcan"):
                value = getattr(args, key, None)
            settings[key] = value if value is not None else previous.get(key, default)
        settings["nibi_jobs"] = ",".join(resources[name])
        if (settings["nibi_memory_mb"] < 512 or not math.isfinite(settings["nibi_outage_s"])
                or settings["nibi_outage_s"] <= 0):
            raise ValueError("Remote evaluation needs at least 512 MiB per task and a positive finite outage interval")
        remotes[name] = settings
    if remotes:
        merged["evaluation_remotes"] = remotes
    if backend in ("nibi", "vulcan"):
        merged.update(remotes[backend])
    if resume_dir is not None:
        if ((resume_dir / "nibi_eval").exists() and not (resume_dir / "evaluation_routes").exists()
                and backend not in ("nibi", "vulcan")):
            raise ValueError("A durable remote run must resume with its original --evaluation-backend")
        if (resume_dir / "evaluation_routes").exists() and merged["evaluation_backend"] != "mixed":
            raise ValueError("A mixed evaluation run must retain its evaluation resource dictionary on resume")
