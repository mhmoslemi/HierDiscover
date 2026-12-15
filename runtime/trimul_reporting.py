"""Repeated TriMul measurements for reporting, never for search or training.

TTT-Discover Table 4 reports 10 independent full evaluations and 95% CIs:
https://jankautz.com/publications/TTTDiscover_ICML26.pdf#page=12
The paper/released code do not specify the CI estimator. We explicitly use
Student's t interval (9 degrees of freedom), with sample standard deviation.
Each observation is a complete leaderboard evaluation's geometric-mean runtime
in microseconds, not an individual CUDA timing or an inverse-runtime reward.
Trials are spread round-robin across the rollout evaluation GPUs, one at a time
per device; statistics pool all ten observations and each trial records its GPU.
Per-trial records live in stepNN/stepNN.trimul-report.json. Step/final summaries
and result.txt contain separate reporting fields; the sampler keeps its original
single-evaluation scores. Failed trials make reporting unavailable, rather than
producing an average over only successful trials.
"""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time


TRIALS = 10
T_CRITICAL_95_DF9 = 2.2621571627409915
PROTOCOL = {
    "trials": TRIALS,
    "confidence_level": 0.95,
    "ci_method": "student_t",
    "ci_formula": "mean +/- t(0.975, 9) * sample_std / sqrt(10)",
    "std_ddof": 1,
    "sample_unit": "full leaderboard evaluation geometric-mean runtime in microseconds",
    "reference": "https://jankautz.com/publications/TTTDiscover_ICML26.pdf#page=12",
    "reference_ci_estimator": "unspecified in paper and released code",
}


def report_path(root, step):
    return Path(root) / f"step{step:02d}" / f"step{step:02d}.trimul-report.json"


def report_completed(root, step):
    path = report_path(root, step)
    return path.is_file() and bool(json.loads(path.read_text(encoding="utf-8")).get("completed"))


def code_hash(code):
    return hashlib.sha256(code.strip().encode("utf-8")).hexdigest()


def runtime_statistics(values):
    """Summarize all ten fresh trials; never discard invalid observations."""
    values = [float(value) for value in values]
    if len(values) != TRIALS or any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError("TriMul reporting requires ten finite, positive runtimes")
    mean = statistics.fmean(values)
    std = statistics.stdev(values)
    margin = T_CRITICAL_95_DF9 * std / math.sqrt(TRIALS)
    return {"n": TRIALS, "mean_us": mean, "std_us": std,
            "ci95_low_us": mean - margin, "ci95_high_us": mean + margin}


def _save(path, report):
    from experiment_io import _atomic_write_text

    _atomic_write_text(path, json.dumps(report, indent=2, allow_nan=False) + "\n")


def load_reports(root, max_step=None):
    reports = {}
    for path in sorted(Path(root).glob("step*/step*.trimul-report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        step = int(report["step"])
        if max_step is None or step <= max_step:
            reports[step] = report
    return reports


def _find_report(reports, code, found_step):
    if not code or found_step is None:
        return None
    digest = code_hash(code)
    for step in sorted(reports, reverse=True):
        for key in ("step_best", "previous_best"):
            candidate = reports[step].get(key)
            if (candidate is not None and candidate["code_sha256"] == digest
                    and candidate["found_step"] == int(found_step)):
                return candidate
    return None


def _summary(candidate):
    if candidate is None:
        return None
    return {**{key: value for key, value in candidate.items() if key != "trials"},
            "confidence_level": PROTOCOL["confidence_level"], "ci_method": PROTOCOL["ci_method"]}


def state_report(root, state, max_step=None):
    if state is None:
        return None
    return _summary(_find_report(load_reports(root, max_step), state.code, state.timestep))


def step_statistics(root, step, step_best, best_seen):
    reports = load_reports(root, step)
    return {
        label: _summary(_find_report(reports, state.code, state.timestep)) if state else None
        for label, state in (("step_best", step_best), ("best_seen", best_seen))
    }


def curve_statistics(root, steps):
    """Follow the search-selected incumbent; never minimize reporting means."""
    reports = load_reports(root, max(steps))
    if not reports:
        return None  # Legacy runs without repeated measurements keep their old plot.
    points, incumbent = [], None
    for step in steps:
        report = reports.get(step, {})
        step_best = report.get("step_best")
        for candidate in (report.get("previous_best"), step_best):
            if candidate is not None and (
                    incumbent is None or candidate["selection_raw_score_us"] < incumbent["selection_raw_score_us"]):
                incumbent = candidate
        # The sampler snapshot is authoritative (including exact ties).
        snapshot_path = Path(root) / f"step{step:02d}" / f"step{step:02d}.best.json"
        if snapshot_path.is_file():
            snapshot = json.loads(snapshot_path.read_text(encoding="utf-8"))
            incumbent = _find_report({i: value for i, value in reports.items() if i <= step},
                                     snapshot.get("code"), snapshot.get("found_step"))
        points.append({"step_best": _summary(step_best), "best_seen": _summary(incumbent)})
    return points


def print_statistics(step, label, candidate):
    prefix = f"[step {step}] TriMul {label} reporting"
    if candidate is None:
        print(f"{prefix}: unavailable", flush=True)
    elif candidate["status"] != "complete":
        print(f"{prefix}: {candidate['status']} "
              f"({candidate.get('valid_trials', 0)}/{TRIALS} valid trials)", flush=True)
    else:
        print(f"{prefix}: mean={candidate['mean_us']:.9f} µs; "
              f"std={candidate['std_us']:.9f} µs; "
              f"95% CI=[{candidate['ci95_low_us']:.9f}, {candidate['ci95_high_us']:.9f}] µs; "
              f"n={candidate['n']} (Student-t)", flush=True)


def _evaluate_trials(reporters, candidate, code, timeout_s, step, key, path, report):
    """Keep one trial per GPU in flight; persist completions on this thread."""
    from problems.base import ParentContext
    from runtime.gpu_monitor import cancel_on_error

    gpu_ids = list(reporters)
    monitors = reporters[gpu_ids[0]].gpu_monitors
    completed = {trial["trial"] for trial in candidate["trials"]}
    if (len(completed) != len(candidate["trials"])
            or not completed <= set(range(1, TRIALS + 1))):
        raise ValueError(f"Invalid TriMul reporting trial IDs in {path}: {key}")
    pending = {
        gpu_id: iter(trial for trial in range(index + 1, TRIALS + 1, len(gpu_ids))
                     if trial not in completed)
        for index, gpu_id in enumerate(gpu_ids)
    }
    response = f"```python\n{code}\n```"

    def evaluate(gpu_id, trial):
        print(f"[step {step}] TriMul {key} reporting trial {trial}/{TRIALS} "
              f"on physical GPU {gpu_id}", flush=True)
        started = time.monotonic()
        result = reporters[gpu_id].compute_reward(response, ParentContext(), timeout_s)
        if result.failure_kind == "infrastructure":
            raise RuntimeError(f"TriMul reporting infrastructure failed: {result.msg}")
        raw = result.raw_score
        valid = bool(result.valid and raw is not None and math.isfinite(float(raw)) and raw > 0)
        return {
            "trial": trial, "gpu_id": gpu_id, "valid": valid,
            "runtime_us": float(raw) if valid else None,
            "failure_kind": result.failure_kind, "msg": result.msg,
            "elapsed_s": time.monotonic() - started,
            **{k: v for k, v in result.metrics.items() if k.startswith("gpu_guard_")},
        }

    error = None
    with ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool, cancel_on_error(monitors):
        futures = {}

        def submit_next(gpu_id):
            trial = next(pending[gpu_id], None)
            if trial is not None:
                futures[pool.submit(evaluate, gpu_id, trial)] = gpu_id

        for gpu_id in gpu_ids:
            submit_next(gpu_id)
        while futures:
            done, _ = wait(futures, return_when=FIRST_COMPLETED)
            available = []
            for future in done:
                gpu_id = futures.pop(future)
                if future.cancelled():
                    continue
                try:
                    result = future.result()
                except BaseException as exc:
                    if error is None:
                        error = exc
                        # In monitor mode an idle wait can be unbounded.
                        for monitor in (monitors or {}).values():
                            monitor.cancelled.set()
                else:
                    candidate["trials"].append(result)
                    candidate["trials"].sort(key=lambda trial: trial["trial"])
                    _save(path, report)
                    available.append(gpu_id)
            if error is None:
                for gpu_id in available:
                    submit_next(gpu_id)
            else:
                # Drain and save already-running trials before propagating the
                # failure. The supervisor must not restore models meanwhile.
                for future in futures:
                    future.cancel()
    if error is not None:
        raise error


def evaluate_step_best(root, step, batch, problem):
    """Run after the rollout pool joins, before the supervisor restores models.

    Distribute ten trials across the rollout evaluation GPUs, with one trial at
    a time per GPU through the same compute_reward / leaderboard subprocess path.
    Save each trial so a restart resumes only missing trials. Failed correctness
    trials remain visible and prevent averaging only the surviving trials.
    """
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("TriMul reporting must run in the isolated evaluation coordinator")
    from experiment_io import load_best_state_snapshot
    from problems.gpu_mode import GpuMode
    from runtime.trimul_evaluation import load_result, rollout_path

    root = Path(root)
    selected = None
    # Match the trainer's per-group/per-rollout best-candidate order, including ties.
    for row in sorted(batch["candidates"], key=lambda row: (row["group"], row["rollout"])):
        path = rollout_path(root, step, row)
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        raw = meta.get("raw_score")
        if (meta.get("valid") and raw is not None and math.isfinite(float(raw))
                and float(raw) > 0 and (selected is None or float(raw) < selected[0])):
            selected = (float(raw), row, path)

    targets = {}
    if selected is not None:
        raw, row, path = selected
        response = path.read_bytes().decode("utf-8")
        result = load_result(path, response, row["final_answer"])
        targets["step_best"] = (result.code, {
            "found_step": step, "group": row["group"], "rollout": row["rollout"],
            "selection_raw_score_us": raw,
        })

    # On a run resumed from before this feature, the incumbent may have no
    # repeated measurements yet. Measure it here too, while models are absent.
    previous = load_best_state_snapshot(root, max_step=step - 1)
    reports = load_reports(root, step)
    if (previous and previous.get("code") and previous.get("raw_score") is not None
            and not _find_report({i: report for i, report in reports.items() if i < step},
                                 previous["code"], previous["found_step"])):
        targets["previous_best"] = (previous["code"], {
            "found_step": previous["found_step"],
            "selection_raw_score_us": previous["raw_score"],
        })

    gpu_ids = list(problem.kernel_gpu_ids)
    if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError("TriMul reporting requires distinct rollout evaluation GPUs")
    context = {"gpu_ids": gpu_ids, **{key: problem.cfg.get(key) for key in (
        "gpu_type", "triton_version", "kernel_python", "kernel_timeout_s")}}
    path = report_path(root, step)
    report = reports.get(step)
    if report is None:
        report = {"version": 2, "step": step, "reporting_only": True,
                  "protocol": PROTOCOL, "context": context, "completed": False,
                  "step_best": None}
    else:
        legacy_context = {"gpu_id": gpu_ids[0], **{key: value for key, value in context.items()
                                                 if key != "gpu_ids"}}
        if report["protocol"] != PROTOCOL or report["context"] not in (context, legacy_context):
            raise ValueError(f"Cannot mix different TriMul reporting environments in {path}")
        if report["context"] == legacy_context:
            if report.get("completed"):
                return report  # Preserve completed single-GPU reports as measured.
            for key in ("step_best", "previous_best"):
                candidate = report.get(key)
                if candidate is not None:
                    legacy_gpu = candidate.pop("gpu_id", gpu_ids[0])
                    for trial in candidate["trials"]:
                        trial.setdefault("gpu_id", legacy_gpu)
                    candidate["gpu_ids"] = gpu_ids
            report.update(version=2, context=context)

    for key, (code, identity) in targets.items():
        identity = {**identity, "code_sha256": code_hash(code), "gpu_ids": gpu_ids}
        if report.get(key) is None:
            report[key] = {**identity, "status": "running", "trials": []}
        elif any(report[key].get(name) != value for name, value in identity.items()):
            raise ValueError(f"TriMul reporting candidate changed in {path}: {key}")
    _save(path, report)

    reporters = {}
    for key, (code, _identity) in targets.items():
        candidate = report[key]
        if candidate["status"] in ("complete", "failed"):
            continue
        if not reporters:
            for gpu_id in gpu_ids:
                reporter = GpuMode(dict(problem.cfg, evaluation_shares_generation=False,
                                       kernel_gpu_id=gpu_id))
                reporter.gpu_monitors = getattr(problem, "gpu_monitors", None)
                reporter.begin_evaluation_batch()
                reporters[gpu_id] = reporter
        _evaluate_trials(reporters, candidate, code, batch["timeout_s"], step, key, path, report)
        candidate["valid_trials"] = sum(trial["valid"] for trial in candidate["trials"])
        if candidate["valid_trials"] == TRIALS:
            candidate.update(runtime_statistics([trial["runtime_us"] for trial in candidate["trials"]]),
                             status="complete")
        else:
            candidate.update(status="failed", n=len(candidate["trials"]),
                             mean_us=None, std_us=None, ci95_low_us=None, ci95_high_us=None)
        _save(path, report)
        print_statistics(step, key, candidate)
    report["completed"] = True
    _save(path, report)
    return report
