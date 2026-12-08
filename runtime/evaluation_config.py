"""Resolve YAML resource routing and the existing single-cluster CLI."""

import math

from config_validation import normalize_evaluation


def configure_evaluation(merged, yaml_config, saved, args, resume_dir):
    from evaluation.nibi import DEFAULT_JOBS

    for key in list(merged):
        if key.startswith(("vulcan", "nibi")) or key == "evaluation_remotes":
            merged.pop(key)

    # Explicit CLI selection wins; otherwise use the current YAML resources.
    backend = args.evaluation_backend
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
