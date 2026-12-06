#!/usr/bin/env python3
"""Reevaluate collected memory failures in the repository's CPU sandbox."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import signal
import sys
import threading
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_key] = "2"


def read(path):
    return json.loads(Path(path).read_text())


def json_default(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=json_default) + "\n")
    temporary.replace(path)


class PeakMemory:
    """Sample aggregate RSS of this evaluator and its sandbox descendants."""

    def __init__(self, path):
        import psutil
        self.psutil = psutil
        self.process = psutil.Process()
        self.path = path
        self.peak = 0
        self.samples = 0
        self.done = threading.Event()
        self.thread = threading.Thread(target=self.monitor, daemon=True)

    def sample(self):
        processes = [self.process, *self.process.children(recursive=True)]
        rss = 0
        for process in processes:
            try:
                rss += process.memory_info().rss
            except (self.psutil.NoSuchProcess, self.psutil.AccessDenied):
                pass
        self.peak = max(self.peak, rss)
        self.samples += 1

    def data(self):
        return {"peak_rss_bytes": self.peak, "peak_rss_gib": self.peak / 1024**3,
                "memory_samples": self.samples, "memory_sample_interval_s": 0.1,
                "memory_measurement": "sampled aggregate RSS: evaluator + sandbox descendants"}

    def monitor(self):
        published = 0
        while not self.done.wait(0.1):
            self.sample()
            if time.monotonic() - published >= 1:
                write(self.path, self.data())
                published = time.monotonic()

    def __enter__(self):
        self.sample()
        self.thread.start()
        return self

    def __exit__(self, *_args):
        self.done.set()
        self.thread.join()
        self.sample()
        write(self.path, self.data())


def cpu_pairs():
    cpus = sorted(os.sched_getaffinity(0))
    physical = {}
    for cpu in cpus:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        physical.setdefault(path.read_text().strip() if path.exists() else str(cpu), cpu)
    cpus = list(physical.values())
    # A CPU quota can be tighter than the process's allowed cpuset.
    quotas = []
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, relative = line.split(":", 2)
        if controllers:
            continue
        base = Path("/sys/fs/cgroup")
        leaf = base / relative.lstrip("/")
        for directory in (leaf, *leaf.parents):
            if directory != base and base not in directory.parents:
                continue
            path = directory / "cpu.max"
            if path.exists():
                quota, period = path.read_text().split()
                if quota != "max":
                    quotas.append(int(quota) // int(period))
    if quotas:
        cpus = cpus[:min(quotas)]
    return [tuple(cpus[i:i + 2]) for i in range(0, len(cpus) - 1, 2)]


def initialize(pairs, stop):
    global STOP
    STOP = stop
    os.sched_setaffinity(0, pairs.get())
    if hasattr(os, "setsid"):
        os.setsid()
    # Raising here lets the sandbox's finally block clean up its own children.
    def interrupted(_signal, _frame):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)


def evaluate(job, cfg, timeout, key, output):
    if STOP.is_set():
        return None
    from problems.base import ParentContext
    from problems.registry import get_problem

    directory = HERE / job["input_dir"]
    cfg = dict(cfg, eval_cpus=2, isolate_eval=True, cpu_pool_eval=False,
               os_scheduled_cpu_evaluation=True)
    cfg.pop("eval_memory_mb", None)
    cfg.pop("verification_timeout_s", None)
    problem = get_problem(job["problem"], cfg)
    problem.sandbox_max_cpus = 2
    started = time.monotonic()
    with PeakMemory(output / job["id"] / "memory.json") as memory:
        try:
            code = (directory / "program.py").read_text()
            answer = "```python\n" + code + "\n```"
            result = problem.compute_reward(
                answer, ParentContext(**read(directory / "parent.json")),
                timeout_s=timeout, final_answer_text=answer,
                memory_limit_bytes=None)
            record = {"id": job["id"], "recovery_key": key, "status": "evaluated",
                "cpu_ids": sorted(os.sched_getaffinity(0)), "memory_limit_bytes": None,
                "sandbox_timeout_s": timeout, "elapsed_s": time.monotonic() - started,
                "result": asdict(result)}
        except Exception:
            record = {"id": job["id"], "recovery_key": key, "status": "infrastructure_error",
                "error": traceback.format_exc(), "elapsed_s": time.monotonic() - started}
    return record | memory.data()


def save_summary(output, jobs, records, baselines):
    counts = Counter()
    best = {}
    for job in jobs:
        record = records.get(job["id"])
        if record is None:
            counts["pending"] += 1
            continue
        result = record.get("result", {})
        category = ("valid" if result.get("valid") else
                    result.get("failure_kind") or record["status"])
        counts[category] += 1
        if result.get("valid") and result.get("raw_score") is not None:
            name = job["problem"]
            if name not in best or result["raw_score"] < best[name]["raw_score"]:
                best[name] = {"id": job["id"], "raw_score": result["raw_score"],
                              "reward": result["reward"], "construction": result["construction"],
                              "code": result["code"]}
    for name, solution in best.items():
        write(output / "best" / f"{name}.json", solution)
        path = output / "best" / f"{name}.py"
        temporary = path.with_suffix(".py.tmp")
        temporary.write_text(solution["code"])
        temporary.replace(path)
    summary = {"total": len(jobs), "counts": dict(counts), "baseline_best": baselines,
          "best": {name: {k: v for k, v in s.items() if k not in {"code", "construction"}}
                   for name, s in best.items()}}
    summary["overall_best"] = {name: dict(baseline) for name, baseline in baselines.items()}
    for name, solution in summary["best"].items():
        if (name not in summary["overall_best"]
                or solution["raw_score"] < summary["overall_best"][name]["raw_score"]):
            summary["overall_best"][name] = solution
    peaks = []
    for job in jobs:
        record = records.get(job["id"], {})
        if "peak_rss_bytes" in record:
            peaks.append({"id": job["id"], "peak_rss_bytes": record["peak_rss_bytes"]})
        path = output / job["id"] / "memory.json"
        if path.exists():
            peaks.append({"id": job["id"], "peak_rss_bytes": read(path)["peak_rss_bytes"]})
    old_path = output / "summary.json"
    if old_path.exists():
        old_peak = read(old_path).get("max_eval_memory")
        if old_peak:
            peaks.append(old_peak)
    if peaks:
        peak = max(peaks, key=lambda value: value["peak_rss_bytes"])
        summary["max_eval_memory"] = peak | {"peak_rss_gib": peak["peak_rss_bytes"] / 1024**3}
    write(output / "summary.json", summary)
    return summary


def event(output, payload):
    with (output / "events.jsonl").open("a") as handle:
        handle.write(json.dumps({"time": time.time(), **payload}) + "\n")


def refresh_summary(output, jobs, records, baselines, previous):
    summary = save_summary(output, jobs, records, baselines)
    maximum = summary.get("max_eval_memory", {})
    old_peak = previous.get("max_eval_memory", {}).get("peak_rss_bytes", 0)
    if maximum.get("peak_rss_bytes", 0) > old_peak:
        print(f"MAX EVAL MEMORY SO FAR: {maximum['peak_rss_gib']:.3f} GiB "
              f"({maximum['id']})", flush=True)
        event(output, {"event": "new_memory_peak", **maximum})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--memory-estimate-gib", type=float, default=10,
                        help="RAM estimate for queue concurrency only; no process memory cap")
    parser.add_argument("--workers", type=int, help="Upper bound; default uses available CPU pairs and RAM")
    parser.add_argument("--timeout", type=float, help="Override original sandbox cutoffs in seconds")
    parser.add_argument("--problem", choices=("ac1", "erdos"), help="Default: both")
    parser.add_argument("--output", type=Path, default=HERE / "results_uncapped")
    parser.add_argument("--retry-failed", action="store_true")
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Run this on the Linux server; CPU affinity is required")
    if not math.isfinite(args.memory_estimate_gib) or args.memory_estimate_gib <= 0:
        parser.error("--memory-estimate-gib must be positive and finite")
    if args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    if args.timeout is not None and (not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("--timeout must be positive and finite")
    manifest = read(HERE / "manifest.json")
    jobs = [job for job in manifest["jobs"] if args.problem is None or job["problem"] == args.problem]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "controller.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args, manifest, jobs, output)


def execute(args, manifest, jobs, output):
    import psutil  # Existing project dependency; fail before launching workers if unavailable.
    from runtime.host_memory import host_memory_info
    baselines = {name: run["baseline_best"] for name, run in manifest["runs"].items()
                 if "baseline_best" in run and (args.problem is None or name == args.problem)}
    if len(baselines) != len({job["problem"] for job in jobs}):
        raise ValueError("Update manifest.json too: original best scores are required for tracking")

    sources = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in (
        "problems/base.py", "problems/ac_inequalities.py", "problems/erdos.py",
        "evaluation/sandbox.py", "evaluation/reward.py", "generation/output_validation.py",
        "config_validation.py")}
    records, pending = {}, []
    for job in jobs:
        directory = HERE / job["input_dir"]
        for name, expected in job["sha256"].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
                raise ValueError(f"Recovery input changed: {directory / name}")
        cfg = manifest["runs"][job["problem"]]["config"]
        timeout = args.timeout if args.timeout is not None else cfg["sandbox_timeout_s"]
        key = hashlib.sha256(json.dumps({"inputs": job["sha256"], "config": cfg,
              "memory_limit_bytes": None, "timeout": timeout,
              "evaluator_sources": sources}, sort_keys=True).encode()).hexdigest()
        path = output / job["id"] / "result.json"
        if path.exists():
            cached = read(path)
            if cached.get("recovery_key") != key:
                raise ValueError("Recovery settings changed; use a different --output directory")
            if not args.retry_failed or cached.get("result", {}).get("valid"):
                records[job["id"]] = cached
                continue
        pending.append((job, cfg, timeout, key))
    write(output / "settings.json", {"cpus_per_evaluation": 2, "memory_limit_bytes": None,
          "memory_estimate_gib": args.memory_estimate_gib,
          "timeout_override": args.timeout, "python": sys.version, "evaluator_sources": sources})
    summary = save_summary(output, jobs, records, baselines)
    for name, best in summary["overall_best"].items():
        print(f"[{name}] best to beat: {best['raw_score']:.15f} (lower is better)", flush=True)
    if not pending:
        print(f"All {len(jobs)} selected results already saved: {output}")
        return
    pairs = cpu_pairs()
    info = host_memory_info()
    if not info:
        raise RuntimeError("Cannot establish available host/cgroup RAM")
    reserve = max(4 * 1024**3, int(info["total"] * 0.1))
    ram_slots = max(0, (info["available"] - reserve) // int((args.memory_estimate_gib + 1) * 1024**3))
    workers = min(len(pairs), ram_slots, args.workers or len(pairs), len(pending))
    if workers < 1:
        raise RuntimeError("Insufficient available CPU pairs or RAM for one evaluation")
    print(f"Queued {len(pending)}; cached {len(records)}; {workers} workers, "
          "2 CPUs per sandbox; no process memory cap; GPUs disabled", flush=True)
    context = mp.get_context("spawn")
    queue, stop = context.Queue(), context.Event()
    for pair in pairs[:workers]:
        queue.put(pair)
    pool = ProcessPoolExecutor(max_workers=workers, mp_context=context,
                               initializer=initialize, initargs=(queue, stop))
    futures = {}
    try:
        for job, cfg, timeout, key in pending:
            future = pool.submit(evaluate, job, cfg, timeout, key, output)
            futures[future] = job
        remaining = set(futures)
        while remaining:
            completed, remaining = wait(remaining, timeout=10, return_when=FIRST_COMPLETED)
            if not completed:
                summary = refresh_summary(output, jobs, records, baselines, summary)
            for future in completed:
                job = futures[future]
                record = future.result()
                if record is None:
                    continue
                write(output / job["id"] / "result.json", record)
                records[job["id"]] = record
                result = record.get("result", {})
                score = result.get("raw_score")
                detail = f"score={score:.15f}" if score is not None else result.get("msg", record.get("error", ""))
                previous = summary["overall_best"][job["problem"]]["raw_score"]
                peak = record["peak_rss_gib"]
                print(f"[{len(records)}/{len(jobs)}] {job['id']}: {detail}; peak RSS={peak:.3f} GiB", flush=True)
                if result.get("valid") and score is not None and score < previous:
                    print(f"NEW RUN BEST [{job['problem']}]: {previous:.15f} -> {score:.15f} "
                          f"({job['id']})", flush=True)
                    event(output, {"event": "new_best", "id": job["id"], "problem": job["problem"],
                                   "previous_raw_score": previous, "raw_score": score})
                summary = refresh_summary(output, jobs, records, baselines, summary)
    except KeyboardInterrupt:
        stop.set()
        for future in futures:
            future.cancel()
        for process in pool._processes.values():
            if process.is_alive():
                process.terminate()
        print("Stopped. Saved results retained; rerun the same command to continue.", flush=True)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        save_summary(output, jobs, records, baselines)


if __name__ == "__main__":
    main()
