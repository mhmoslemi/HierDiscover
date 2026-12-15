"""Durable handoff to a TriMul evaluator with no trainer running."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
import time


class EvaluationHandoff(Exception):
    def __init__(self, path):
        self.path = path
        super().__init__(str(path))


def batch_path(root, step):
    return Path(root) / f"step{step:02d}" / "trimul_evaluation.json"


def _save_batch(path, batch):
    from experiment_io import _atomic_write_text

    _atomic_write_text(path, json.dumps(batch, allow_nan=False))


def completed_batch(root, step, *, config=None):
    from runtime.trimul_reporting import report_completed

    path = batch_path(root, step)
    if not path.is_file():
        return None
    batch = json.loads(path.read_text(encoding="utf-8"))
    if not batch["completed"] or not report_completed(root, step):
        # Protection is an operational launch setting. Keep the saved kernels,
        # rewards, and benchmark configuration intact when resuming a handoff.
        if config is not None:
            from runtime.gpu_cleanup import GUARD_CONFIG_KEYS
            updates = {key: config[key] for key in GUARD_CONFIG_KEYS
                       if key in config and batch["config"].get(key) != config[key]}
            if updates:
                batch["config"].update(updates)
                _save_batch(path, batch)
        raise EvaluationHandoff(path)
    return batch


def request_batch(root, step, problem, timeout_s, candidates, **scoring):
    path = batch_path(root, step)
    _save_batch(path, {
        "step": step, "config": problem.cfg, "timeout_s": timeout_s,
        "candidates": candidates, "scoring": scoring, "completed": False,
    })
    raise EvaluationHandoff(path)


def rollout_path(root, step, row):
    return (Path(root) / f"step{step:02d}" /
            f"step{step:02d}_group{row['group']:02d}_rollout{row['rollout']:03d}.txt")


def check_parents(root, step, parents):
    path = batch_path(root, step).with_name(f"step{step:02d}.parents.json")
    saved = json.loads(path.read_text(encoding="utf-8"))["parents"]
    if [row["parent_id"] for row in saved] != [str(parent.id) for parent in parents]:
        raise RuntimeError(f"Cannot restore the selected TriMul parents from {path}")


def read_rollout(root, step, row):
    path = rollout_path(root, step, row)
    prompt = path.with_suffix(".prompt.txt").read_bytes().decode("utf-8")
    return path, path.read_bytes().decode("utf-8"), prompt


def load_result(path, text, final_answer):
    from evaluation.reward import extract_python_code
    from problems.base import RewardResult

    meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    code = extract_python_code(text, final_answer_text=final_answer) if meta["valid"] else ""
    if meta["valid"] and not code:
        raise ValueError(f"Saved TriMul result has no kernel source: {path}")
    return RewardResult(
        reward=meta["reward"], raw_score=meta["raw_score"], valid=meta["valid"],
        parsed=meta["parsed"], ran=meta["ran"], msg=meta["msg"],
        stdout=meta["sandbox_stdout"], code=code, failure_kind=meta["failure_kind"],
        construction=[] if meta["valid"] else None, poisson=meta.get("poisson"),
        metrics={k: v for k, v in meta.items() if k.startswith("gpu_guard_")},
    )


def evaluate_batch(path):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("TriMul evaluation coordinator requires an empty CUDA_VISIBLE_DEVICES")

    from problems.gpu_mode import GpuMode
    from runtime.gpu_eval_guard import evaluation_gpu_guard
    from runtime.trimul_reporting import report_completed

    path = Path(path)
    batch = json.loads(path.read_text(encoding="utf-8"))
    root, step = path.parent.parent, int(batch["step"])
    if batch["completed"] and report_completed(root, step):
        return
    batch["completed"] = False
    problem = GpuMode(batch["config"])
    if problem.problem_type != "trimul" or not problem.kernel_gpu_ids:
        raise ValueError("isolated evaluation requires TriMul and at least one evaluation GPU")
    with evaluation_gpu_guard(batch["config"], problem.kernel_gpu_ids) as monitors:
        problem.gpu_monitors = monitors
        _evaluate_pending_batch(path, batch, problem)
    # Do not let the supervisor restore models until protection is released.
    batch["completed"] = True
    _save_batch(path, batch)


def _evaluate_pending_batch(path, batch, problem):
    from experiment_io import save_rollout
    from generation.gen_workers import make_progress_bar
    from problems.base import ParentContext, RewardResult
    from runtime.gpu_monitor import cancel_on_error
    from runtime.trimul_reporting import evaluate_step_best

    root, step = path.parent.parent, int(batch["step"])
    problem.begin_evaluation_batch()

    def evaluate(row):
        response_path = rollout_path(root, step, row)
        metadata = json.loads(response_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        if metadata.get("trimul_isolated_evaluation"):
            return metadata["raw_score"] if metadata["valid"] else None
        response = response_path.read_bytes().decode("utf-8")
        if row["format_issue"] is not None:
            result = RewardResult(reward=problem.fail_score, msg=row["format_issue"], failure_kind="code")
        else:
            result = problem.compute_reward(response, ParentContext(), batch["timeout_s"],
                                            final_answer_text=row["final_answer"])
        if result.failure_kind == "infrastructure":
            raise RuntimeError(f"TriMul evaluation infrastructure failed: {result.msg}")
        outcome = asdict(result)
        outcome.pop("code")
        outcome.pop("construction")
        outcome.update(outcome.pop("metrics"))
        outcome["sandbox_stdout"] = outcome.pop("stdout")
        metadata.update(outcome, status="evaluated", trimul_isolated_evaluation=True)
        save_rollout(root, step, row["group"], row["rollout"], response, metadata,
                     artifacts_already_saved=True)
        return result.raw_score if result.valid else None

    begin = time.monotonic()
    best = batch["scoring"].get("previous_best_raw")
    bar = None
    try:
        with (ThreadPoolExecutor(max_workers=len(problem.kernel_gpu_ids)) as pool,
              cancel_on_error(problem.gpu_monitors)):
            futures = [pool.submit(evaluate, row) for row in batch["candidates"]]
            try:
                for future in as_completed(futures):
                    raw = future.result()
                    if bar is None:
                        bar = make_progress_bar(len(futures), desc="evaluating TriMul", initial=1)
                    else:
                        bar.update(1)
                    if raw is not None and (best is None or raw < best):
                        getattr(bar, "write", print)(f"[step {step}] best kernel runtime: {raw:.9f} µs")
                        best = raw
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    finally:
        if bar is not None:
            bar.close()
    batch["evaluation_seconds"] = batch.get("evaluation_seconds", 0.0) + time.monotonic() - begin
    _save_batch(path, batch)
    # The supervisor cannot restore vLLM/training until this process exits.
    # Reporting starts only after every rollout evaluator has finished, and
    # writes separate statistics without changing any rollout reward/score.
    reporting_begin = time.monotonic()
    evaluate_step_best(root, step, batch, problem)
    batch["reporting_seconds"] = time.monotonic() - reporting_begin
    _save_batch(path, batch)


if __name__ == "__main__":
    from diagnostics.console import _install_console_timestamps, _install_terminal_log, bind_setting_log

    _install_console_timestamps()
    log = _install_terminal_log()
    run_file = Path(os.environ["TTT_SUPERVISOR_RUN_FILE"])
    run_dir = Path(run_file.read_text(encoding="utf-8").strip())
    log.bind(run_dir / "temirnal.log")
    bind_setting_log(run_dir / "setting.log")
    evaluate_batch(sys.argv[1])
