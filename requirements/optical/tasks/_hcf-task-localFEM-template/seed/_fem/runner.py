"""Launch one FEM job as a child process and collect its result. FIXED FILE.

Each (band, job kind) gets its own directory under the evaluation work tree::

    <work>/band_<label>/<kind>/job.json        the fully resolved job
    <work>/band_<label>/<kind>/fem.result.json the child's result (resume cache)
    <work>/band_<label>/<kind>/fem.log         the child's stdout/stderr

Why a child process per job:

* memory — the sparse LU of an order-2 mixed solve takes GBs and is only
  reliably returned to the OS when the process exits;
* timeouts — a runaway factorization can be killed without killing the
  evaluator;
* threads — the solve is SuperLU + ARPACK, dominated by tiny BLAS calls that
  LOSE to sync/spin when BLAS is over-threaded (measured up to 60x slower on a
  30-core machine). Each child is pinned to ``HCF_FEM_THREADS`` BLAS/OpenMP
  threads (default 1); use more jobs, never more threads per job.

Cleanup mirrors the COMSOL runner: when the evaluation ends everything but
``*.log`` is deleted, unless ``HCF_COMSOL_KEEP_MPH=1`` keeps the whole tree.
"""

from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import time

KEPT_SUFFIXES = {".log"}
_JOB_SCRIPT = pathlib.Path(__file__).resolve().parent / "job.py"
_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def keep_workdir_enabled() -> bool:
    return os.environ.get("HCF_COMSOL_KEEP_MPH", "0").strip() == "1"


def _child_env(threads: int) -> dict:
    env = os.environ.copy()
    for var in _THREAD_VARS:
        env[var] = str(threads)
    return env


def run_job(job: dict, job_dir, timeout_s: int, threads: int, force: bool = False) -> dict:
    """Run *job* in a child process; return its parsed result dict.

    A previous ``fem.result.json`` for an identical ``job.json`` is reused
    unless *force* is set (``HCF_COMSOL_FORCE=1``).
    """
    job_dir = pathlib.Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    job_file = job_dir / "job.json"
    result_file = job_dir / "fem.result.json"
    log_file = job_dir / "fem.log"
    job_text = json.dumps(job, indent=1, sort_keys=True)

    if (not force and result_file.is_file() and job_file.is_file()
            and job_file.read_text(encoding="utf-8") == job_text):
        result = json.loads(result_file.read_text(encoding="utf-8"))
        result["resumed"] = True
        return result

    result_file.unlink(missing_ok=True)
    job_file.write_text(job_text, encoding="utf-8")
    start = time.time()
    with open(log_file, "w", encoding="utf-8") as log:
        try:
            proc = subprocess.run(
                [sys.executable, str(_JOB_SCRIPT), str(job_file), str(result_file)],
                stdout=log, stderr=subprocess.STDOUT, env=_child_env(threads),
                timeout=timeout_s, check=False,
            )
        except subprocess.TimeoutExpired:
            raise RuntimeError(
                f"FEM {job['kind']} job at {job['wavelength_nm']:g} nm exceeded "
                f"{timeout_s} s (HCF_EVAL_TIMEOUT_S); log: {log_file}") from None
    if proc.returncode != 0 or not result_file.is_file():
        tail = log_file.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-15:]
        raise RuntimeError(
            f"FEM {job['kind']} job at {job['wavelength_nm']:g} nm failed "
            f"(exit {proc.returncode}); last log lines:\n  " + "\n  ".join(tail))
    result = json.loads(result_file.read_text(encoding="utf-8"))
    result["resumed"] = False
    result["process_wall_s"] = round(time.time() - start, 3)
    return result


def cleanup_workdir(directory, *, force: bool = False) -> int:
    """Remove every scratch file under *directory*, keeping only logs.

    Returns how many files were removed. Honours ``HCF_COMSOL_KEEP_MPH=1``
    unless *force* is set: that variable keeps the whole work tree.
    """
    if keep_workdir_enabled() and not force:
        return 0
    root = pathlib.Path(directory)
    if not root.is_dir():
        return 0
    removed = 0
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix in KEPT_SUFFIXES:
            continue
        try:
            path.unlink()
            removed += 1
        except OSError:
            pass
    # Deepest first, so a directory emptied by its children can go too.
    for path in sorted(root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
        if path.is_dir():
            try:
                path.rmdir()
            except OSError:
                pass
    try:
        root.rmdir()
    except OSError:
        pass
    return removed
