"""Reporting must preserve rollout scores, model isolation, and candidate identity."""

import json
import math
from pathlib import Path
import threading
from types import SimpleNamespace

import pytest

from experiment_io import append_step_result, save_best_state_snapshot, save_final_summary
from problems.base import RewardResult
from runtime import run_supervisor, trimul_evaluation, trimul_reporting


def source(name):
    return f"@triton.jit\ndef kernel_{name}():\n    pass"


def make_batch(root, step=0, names=("slow", "fast", "bad")):
    root.mkdir(parents=True, exist_ok=True)
    config = {"problem": "gpu_mode", "problem_type": "trimul", "gpu_ids": [4, 7],
              "kernel_gpu_id": 4, "evaluation_shares_generation": True}
    (root / "config.json").write_text(json.dumps(config))
    candidates = []
    for index, name in enumerate(names):
        row = {"group": 0, "rollout": index, "format_issue": None, "final_answer": None}
        path = trimul_evaluation.rollout_path(root, step, row)
        path.parent.mkdir(exist_ok=True)
        path.write_text(f"```python\n{source(name)}\n```")
        path.with_suffix(".meta.json").write_text(json.dumps({"step": step, "valid": False}))
        candidates.append(row)
    path = trimul_evaluation.batch_path(root, step)
    batch = {"step": step, "config": config, "timeout_s": 17,
             "candidates": candidates, "scoring": {"previous_best_raw": None}, "completed": False}
    path.write_text(json.dumps(batch))
    return path


@pytest.fixture
def evaluator(monkeypatch):
    import problems.gpu_mode

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    state = SimpleNamespace(rollouts=[], repeats=[], idle_checks=[], active=0,
                            interrupt_at=None, fail_at=None, infrastructure_at=None)
    lock = threading.Lock()

    class FakeGpuMode:
        problem_type = "trimul"
        fail_score = 0.0

        def __init__(self, cfg):
            self.cfg = cfg
            self.reporting = not cfg["evaluation_shares_generation"]
            self.kernel_gpu_ids = [cfg["kernel_gpu_id"]] if self.reporting else cfg["gpu_ids"]

        def begin_evaluation_batch(self):
            assert state.active == 0
            assert __import__("os").environ["CUDA_VISIBLE_DEVICES"] == ""
            state.idle_checks.append(list(self.kernel_gpu_ids))

        def compute_reward(self, response, parent, timeout, **kwargs):
            assert timeout == 17
            name = next(name for name in ("slow", "fast", "bad", "previous")
                        if f"kernel_{name}" in response)
            if self.reporting:
                assert state.active == 0  # All rollout threads have joined.
                assert self.kernel_gpu_ids == [4]  # Never rotate across devices.
                state.repeats.append(name)
                trial = len(state.repeats)
                if trial == state.interrupt_at:
                    raise KeyboardInterrupt("simulated interruption")
                if trial == state.infrastructure_at:
                    return RewardResult(msg="device unavailable", failure_kind="infrastructure")
                if trial == state.fail_at:
                    return RewardResult(msg="correctness failed", failure_kind="constraint")
                raw = 999.0 + trial
            else:
                with lock:
                    state.active += 1
                    state.rollouts.append(name)
                try:
                    if name == "bad":
                        return RewardResult(msg="incorrect", failure_kind="constraint")
                    raw = {"slow": 200.0, "fast": 100.0}[name]
                finally:
                    with lock:
                        state.active -= 1
            return RewardResult(valid=True, parsed=True, ran=True, raw_score=raw,
                                reward=1500 / raw, code=source(name), construction=[])

    monkeypatch.setattr(problems.gpu_mode, "GpuMode", FakeGpuMode)
    return state


def read_report(root, step=0):
    return json.loads(trimul_reporting.report_path(root, step).read_text())


def test_mean_sample_std_and_student_t_ci_are_over_full_runtime_observations():
    from scipy.stats import sem, t

    values = list(range(100, 110))
    result = trimul_reporting.runtime_statistics(values)
    assert result["mean_us"] == 104.5
    assert result["std_us"] == pytest.approx(math.sqrt(82.5 / 9))
    low, high = t.interval(0.95, df=9, loc=104.5, scale=sem(values))
    assert result["ci95_low_us"] == pytest.approx(low)
    assert result["ci95_high_us"] == pytest.approx(high)


@pytest.mark.parametrize("values", [[1] * 9, [1] * 11, [1] * 9 + [0],
                                    [1] * 9 + [-1], [1] * 9 + [math.inf], [1] * 9 + [math.nan]])
def test_invalid_or_incomplete_trials_cannot_produce_statistics(values):
    with pytest.raises(ValueError):
        trimul_reporting.runtime_statistics(values)


def test_batch_repeats_only_the_step_winner_without_replacing_rollout_scores(tmp_path, evaluator):
    path = make_batch(tmp_path)
    trimul_evaluation.evaluate_batch(path)
    assert sorted(evaluator.rollouts) == ["bad", "fast", "slow"]
    assert evaluator.repeats == ["fast"] * 10
    assert evaluator.idle_checks == [[4, 7], [4]]
    report = read_report(tmp_path)
    assert report["completed"] and report["reporting_only"]
    winner = report["step_best"]
    assert winner["selection_raw_score_us"] == 100
    assert winner["mean_us"] == 1004.5
    assert winner["code_sha256"] == trimul_reporting.code_hash(source("fast"))
    assert winner["status"] == "complete" and winner["n"] == 10
    batch = trimul_evaluation.completed_batch(tmp_path, 0)
    for row in batch["candidates"]:
        path = trimul_evaluation.rollout_path(tmp_path, 0, row)
        result = trimul_evaluation.load_result(path, path.read_text(), None)
        if row["rollout"] == 1:
            assert result.raw_score == 100 and result.reward == 15 and result.valid
    # Reconnecting a completed batch cannot silently add another ten trials.
    trimul_evaluation.evaluate_batch(trimul_evaluation.batch_path(tmp_path, 0))
    assert len(evaluator.repeats) == 10
    state = SimpleNamespace(id="winner", timestep=0, raw_score=100, value=15, code=source("fast"))
    save_best_state_snapshot(tmp_path, 0, state, metric_name="runtime", maximize=False)
    from analysis.plot_erdos_best_curve import load_best_curve
    _, means, _, count = load_best_curve(tmp_path)
    assert means == [1004.5] and count == 2  # Reporting never becomes more rollouts.


def test_partial_reporting_resumes_without_repeating_completed_rollouts_or_trials(tmp_path, evaluator):
    path = make_batch(tmp_path)
    evaluator.interrupt_at = 4
    with pytest.raises(KeyboardInterrupt):
        trimul_evaluation.evaluate_batch(path)
    partial = read_report(tmp_path)["step_best"]["trials"]
    assert len(partial) == 3 and not json.loads(path.read_text())["completed"]
    with pytest.raises(trimul_evaluation.EvaluationHandoff):
        trimul_evaluation.completed_batch(tmp_path, 0)
    evaluator.interrupt_at = None
    trimul_evaluation.evaluate_batch(path)
    complete = read_report(tmp_path)["step_best"]
    assert complete["status"] == "complete" and len(complete["trials"]) == 10
    assert complete["trials"][:3] == partial
    assert len(evaluator.rollouts) == 3 and len(evaluator.repeats) == 11


def test_failed_trial_is_preserved_without_publishing_a_survivor_average(tmp_path, evaluator):
    path = make_batch(tmp_path)
    evaluator.fail_at = 3
    trimul_evaluation.evaluate_batch(path)
    winner = read_report(tmp_path)["step_best"]
    assert winner["status"] == "failed" and winner["valid_trials"] == 9
    assert winner["n"] == 10 and len(evaluator.repeats) == 10
    assert winner["mean_us"] is None and winner["ci95_low_us"] is None
    assert winner["trials"][2]["failure_kind"] == "constraint"
    assert trimul_evaluation.completed_batch(tmp_path, 0)["completed"]


def test_reporting_infrastructure_failure_blocks_trainer_restoration(tmp_path, evaluator):
    path = make_batch(tmp_path)
    evaluator.infrastructure_at = 3
    with pytest.raises(RuntimeError, match="reporting infrastructure"):
        trimul_evaluation.evaluate_batch(path)
    assert len(read_report(tmp_path)["step_best"]["trials"]) == 2
    with pytest.raises(trimul_evaluation.EvaluationHandoff):
        trimul_evaluation.completed_batch(tmp_path, 0)


@pytest.mark.parametrize("visible", [None, "0", "0,1"])
def test_evaluation_and_reporting_refuse_a_coordinator_with_gpu_visibility(tmp_path, monkeypatch, visible):
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    with pytest.raises(RuntimeError, match="empty CUDA_VISIBLE_DEVICES"):
        trimul_evaluation.evaluate_batch(tmp_path / "unused.json")
    with pytest.raises(RuntimeError, match="isolated evaluation coordinator"):
        trimul_reporting.evaluate_step_best(tmp_path, 0, {}, None)


def test_partial_trials_cannot_be_mixed_across_changed_reporting_environments(tmp_path, evaluator):
    path = make_batch(tmp_path)
    evaluator.interrupt_at = 4
    with pytest.raises(KeyboardInterrupt):
        trimul_evaluation.evaluate_batch(path)
    batch = json.loads(path.read_text())
    batch["config"]["triton_version"] = "different-version"
    path.write_text(json.dumps(batch))
    with pytest.raises(ValueError, match="different TriMul reporting environments"):
        trimul_evaluation.evaluate_batch(path)
    assert len(read_report(tmp_path)["step_best"]["trials"]) == 3
    assert len(evaluator.repeats) == 4


def test_no_valid_candidate_skips_repetitions(tmp_path, evaluator):
    path = make_batch(tmp_path, names=("bad",))
    trimul_evaluation.evaluate_batch(path)
    assert evaluator.repeats == []
    assert read_report(tmp_path)["step_best"] is None
    assert trimul_evaluation.completed_batch(tmp_path, 0)["completed"]


def test_old_completed_batch_is_reported_before_trainer_restarts(tmp_path, evaluator):
    path = make_batch(tmp_path)
    trimul_evaluation.evaluate_batch(path)
    trimul_reporting.report_path(tmp_path, 0).unlink()
    with pytest.raises(trimul_evaluation.EvaluationHandoff):
        trimul_evaluation.completed_batch(tmp_path, 0)
    trimul_evaluation.evaluate_batch(path)
    assert len(evaluator.rollouts) == 3
    assert len(evaluator.repeats) == 20


def test_unreported_incumbent_is_measured_on_resume_and_its_partial_trials_survive(tmp_path, evaluator):
    previous = SimpleNamespace(id="previous", timestep=0, raw_score=50.0,
                               value=30.0, code=source("previous"))
    tmp_path.joinpath("step00").mkdir()
    save_best_state_snapshot(tmp_path, 0, previous, metric_name="runtime", maximize=False)
    path = make_batch(tmp_path, step=1)
    evaluator.interrupt_at = 14
    with pytest.raises(KeyboardInterrupt):
        trimul_evaluation.evaluate_batch(path)
    assert len(read_report(tmp_path, 1)["previous_best"]["trials"]) == 3
    evaluator.interrupt_at = None
    trimul_evaluation.evaluate_batch(path)
    report = read_report(tmp_path, 1)
    assert report["step_best"]["status"] == report["previous_best"]["status"] == "complete"
    assert evaluator.repeats.count("fast") == 10
    assert evaluator.repeats.count("previous") == 11
    assert trimul_reporting.state_report(tmp_path, previous)["mean_us"] > 1000
    assert previous.raw_score == 50.0 and previous.value == 30.0


def test_supervisor_waits_for_reporting_before_starting_another_trainer(tmp_path, evaluator, monkeypatch):
    path = make_batch(tmp_path)
    events = []

    class Child:
        def __init__(self, command, *, env, start_new_session):
            self.command, self.env = command, env
            self.phase = "evaluation" if "runtime.trimul_evaluation" in command else "trainer"
            self.index = len(events)
            if self.index == 2:
                assert len(evaluator.repeats) == 10
                assert read_report(tmp_path)["completed"]
                assert events == ["trainer exited", "evaluation exited"]

        def wait(self):
            if self.phase == "evaluation":
                assert events == ["trainer exited"]
                assert self.env["CUDA_VISIBLE_DEVICES"] == ""
                trimul_evaluation.evaluate_batch(self.command[-1])
            elif self.index == 0:
                Path(self.env["TTT_SUPERVISOR_RUN_FILE"]).write_text(str(tmp_path))
                Path(self.env["TTT_SUPERVISOR_EVAL_FILE"]).write_text(str(path))
            events.append(f"{self.phase} exited")
            return 0

    monkeypatch.setattr(run_supervisor.subprocess, "Popen", Child)
    assert run_supervisor.supervise(["python", "orchestrator.py"]) == 0
    assert events == ["trainer exited", "evaluation exited", "trainer exited"]


def make_curve(root):
    (root / "config.json").write_text(json.dumps({"problem": "gpu_mode", "problem_type": "trimul"}))
    incumbent = None
    for step, (raw, mean, std) in enumerate(((100, 140, 2), (110, 90, 3), (95, 150, 4))):
        directory = root / f"step{step:02d}"
        directory.mkdir()
        state = SimpleNamespace(id=str(step), timestep=step, raw_score=raw,
                                value=1500 / raw, code=source(str(step)))
        candidate = {"found_step": step, "selection_raw_score_us": raw,
                     "code_sha256": trimul_reporting.code_hash(state.code), "status": "complete",
                     "mean_us": mean, "std_us": std, "n": 10,
                     "ci95_low_us": mean - 1, "ci95_high_us": mean + 1, "trials": []}
        trimul_reporting.report_path(root, step).write_text(json.dumps({
            "step": step, "completed": True, "step_best": candidate}))
        if incumbent is None or raw < incumbent.raw_score:
            incumbent = state
        save_best_state_snapshot(root, step, incumbent, metric_name="runtime", maximize=False)
        (directory / f"step{step:02d}.summary.json").write_text(json.dumps({
            "step_best_raw_score": raw, "best_seen_raw_score": incumbent.raw_score}))


def test_plot_uses_incumbent_mean_and_std_even_when_mean_ranking_disagrees(tmp_path, monkeypatch):
    from analysis.plot_erdos_best_curve import load_best_curve, plot_best_curve
    from matplotlib.axes import Axes

    make_curve(tmp_path)
    steps, cumulative, per_step, _ = load_best_curve(tmp_path)
    assert steps == [0, 1, 2]
    assert cumulative == [140, 140, 150]  # Do not select 90, or cumulative-min to 140.
    assert per_step == [140, 90, 150]
    assert load_best_curve(tmp_path, max_step=1)[1] == [140, 140]
    calls = []
    original = Axes.errorbar

    def capture(self, x, y, *, yerr, **kwargs):
        calls.append((list(x), list(y), list(yerr)))
        return original(self, x, y, yerr=yerr, **kwargs)

    monkeypatch.setattr(Axes, "errorbar", capture)
    path = plot_best_curve(tmp_path)
    assert path.is_file() and path.stat().st_size > 1000
    assert calls == [([0, 1, 2], [140, 140, 150], [2, 2, 4])]


def test_failed_reporting_is_a_gap_in_the_curve_not_a_single_score_fallback(tmp_path, capsys):
    from analysis.plot_erdos_best_curve import load_best_curve, plot_best_curve

    make_curve(tmp_path)
    path = trimul_reporting.report_path(tmp_path, 2)
    report = json.loads(path.read_text())
    report["step_best"].update(status="failed", mean_us=None, std_us=None)
    path.write_text(json.dumps(report))
    assert math.isnan(load_best_curve(tmp_path)[1][-1])
    assert plot_best_curve(tmp_path).is_file()
    assert "latest best kernel reporting unavailable" in capsys.readouterr().out


def test_legacy_and_non_trimul_curves_keep_original_scores(tmp_path):
    from analysis.plot_erdos_best_curve import load_best_curve

    make_curve(tmp_path)
    (tmp_path / "config.json").write_text(json.dumps({"problem": "erdos"}))
    assert load_best_curve(tmp_path)[1] == [100, 100, 95]
    (tmp_path / "config.json").write_text(json.dumps({"problem": "gpu_mode", "problem_type": "trimul"}))
    for path in tmp_path.glob("step*/*.trimul-report.json"):
        path.unlink()
    assert load_best_curve(tmp_path)[1] == [100, 100, 95]


def test_text_and_final_summaries_keep_search_score_and_reporting_statistics_separate(tmp_path):
    report = {"status": "complete", **trimul_reporting.runtime_statistics(range(100, 110))}
    summary = {"step_best_raw_score": 90, "best_seen_raw_score": 90,
               "trimul_reporting": {"step_best": report, "best_seen": report}}
    path = append_step_result(tmp_path, 0, summary)
    text = path.read_text()
    assert "step_best_raw=90.000000000000" in text
    assert "best_seen_report_mean_us=104.500000000000" in text
    assert "best_seen_report_ci95_low_us=" in text
    append_step_result(tmp_path, 0, summary)
    assert path.read_text() == text
    save_final_summary(tmp_path, 1500 / 90, source("fast"), 0,
                       best_raw_score=90, trimul_reporting=report)
    final = json.loads((tmp_path / "final.summary.json").read_text())
    assert final["best_raw_score"] == 90
    assert final["trimul_reporting"] == report
