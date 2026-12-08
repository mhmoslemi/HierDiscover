"""One CPU-only reporter, independent of the per-step rollout evaluation pool."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from evaluation.denoising_reporting import DATASETS, REPORT_DATA_DIR, ROOT, prepared_datasets, reporting_program, table_metrics


def reporting_cpu_ids(cfg):
    from runtime.configuration import _isolated_ac1_cpu_pairs, _isolated_evaluation_cpu_ids

    available = _isolated_evaluation_cpu_ids(cfg)
    used = {cpu for pair in _isolated_ac1_cpu_pairs(cfg) for cpu in pair}
    # Avoid sharing a physical core's SMT siblings with regular evaluation.
    def core(cpu):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            return (int((path / "physical_package_id").read_text()),
                    int((path / "core_id").read_text()))
        except (OSError, ValueError):
            return (cpu, cpu)
    used_cores = {core(cpu) for cpu in used}
    spare = [cpu for cpu in available if cpu not in used and core(cpu) not in used_cores]
    count = max(1, int(cfg.eval_cpus))
    if len(spare) < count:
        raise ValueError(f"Denoising reporting needs {count} spare CPUs outside the rollout workers; "
                         "leave that capacity beyond local_eval_workers")
    return tuple(spare[:count])


def ensure_report_data(cfg):
    try:
        return prepared_datasets()
    except (OSError, ValueError, KeyError, TypeError):
        pass
    from evaluation.python_environment import evaluation_environment, resolve_evaluation_python

    python = resolve_evaluation_python(getattr(cfg, "eval_python", None) or sys.executable)
    environment = evaluation_environment(python)
    environment["CUDA_VISIBLE_DEVICES"] = ""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        environment[name] = str(max(1, int(cfg.eval_cpus)))
    print("[denoising-report] preparing PBMC/Tabula once before loading models", flush=True)
    subprocess.run([python, "-m", "evaluation.denoising_reporting", "--prepare"],
                   cwd=ROOT, env=environment, check=True)
    return prepared_datasets()


def evaluate_best(code, cfg):
    from evaluation.sandbox import run_code

    datasets = prepared_datasets()
    results = {}
    for name in DATASETS:
        started = time.monotonic()
        try:
            program = reporting_program(code, cfg, REPORT_DATA_DIR / name)
            outcome = run_code(
                program, "run_denoising", cfg.sandbox_timeout_s,
                max_cpus=cfg.eval_cpus,
                python_executable=getattr(cfg, "eval_python", None))
            if not outcome["ok"]:
                raise RuntimeError(outcome.get("error", "held-out evaluation failed"))
            mse, poisson = outcome["value"]
            results[name] = {"status": "complete", **table_metrics(mse, poisson, datasets[name]["baseline"])}
        except Exception as error:
            results[name] = {"status": "failed", "score": None, "mse": None, "poisson": None,
                             "error": str(error)}
        results[name]["elapsed_s"] = time.monotonic() - started
    return results


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class DenoisingReporter:
    def __init__(self, run_dir, cfg, cpus):
        self.run_dir, self.cfg, self.cpus = Path(run_dir), cfg, tuple(cpus)
        self.submitted = set()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="denoising-report")
        # A data/seed change must not reuse another benchmark's cached numbers.
        self.context = repr((getattr(cfg, "eval_seed", 42), getattr(cfg, "eval_cpus", 2),
                             getattr(cfg, "sandbox_timeout_s", 530)))
        for name in DATASETS:
            path = REPORT_DATA_DIR / name / "baseline.json"
            if path.exists():
                self.context += path.read_text()
        for path in sorted(self.run_dir.glob("step*/step*.best.json")):
            self.submit(int(path.parent.name.removeprefix("step")))

    def submit(self, step):
        try:
            if step in self.submitted:
                return
            directory = self.run_dir / f"step{step:02d}"
            snapshot = json.loads((directory / f"step{step:02d}.best.json").read_text())
            code = snapshot["code"]
            key = hashlib.sha256((self.context + "\n" + code).encode()).hexdigest()
            output = directory / f"step{step:02d}.denoising-report.json"
            if output.exists():
                saved = json.loads(output.read_text())
                if saved.get("code_hash") == key and saved.get("status") in {"complete", "failed"}:
                    self.submitted.add(step)
                    return
            metadata = {"step": step, "state_id": snapshot["state_id"],
                        "found_step": snapshot["found_step"], "code_hash": key,
                        "split_seed": 0, "eval_seed": int(getattr(self.cfg, "eval_seed", 42)),
                        "cpus": list(self.cpus), "status": "pending"}
            _write_json(output, metadata)
            self.pool.submit(self._report, code, metadata, output)
            self.submitted.add(step)
        except Exception as error:
            print(f"[denoising-report] step {step}: could not queue report: {error}", flush=True)

    def _report(self, code, metadata, output):
        cache = self.run_dir / "denoising_reports" / f"{metadata['code_hash']}.json"
        try:
            os.sched_setaffinity(0, set(self.cpus))
            if set(os.sched_getaffinity(0)) != set(self.cpus):
                raise RuntimeError("Could not assign the dedicated reporting CPUs")
            if cache.exists():
                result = json.loads(cache.read_text())
            else:
                result = evaluate_best(code, self.cfg)
                result["status"] = ("complete" if all(result[name]["status"] == "complete" for name in DATASETS)
                                    else "failed")
                _write_json(cache, result)
            _write_json(output, metadata | result)
            print(f"[denoising-report] step {metadata['step']}: {result['status']} → {output}", flush=True)
            for name in DATASETS:
                metrics = result[name]
                print(f"[denoising-report] step {metadata['step']} {name}: "
                      f"score={metrics['score']} MSE={metrics['mse']} Poisson={metrics['poisson']}"
                      + (f" error={metrics['error']}" if metrics.get("error") else ""), flush=True)
        except Exception as error:
            try:
                _write_json(output, metadata | {"status": "failed", "error": str(error)})
            except OSError as write_error:
                print(f"[denoising-report] could not save {output}: {write_error}", flush=True)
            print(f"[denoising-report] step {metadata['step']} failed: {error}", flush=True)

    def close(self, *, wait):
        # No step waits. Normal shutdown drains reports after GPU workers stop.
        self.pool.shutdown(wait=wait, cancel_futures=not wait)
