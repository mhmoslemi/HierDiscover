"""Several runs of one YAML on one shared evaluator, with one-CPU candidates."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from evaluation import shared_service
from evaluation.shared_service import SharedQueue, cpu_pairs, execute_payload
from runtime import run_seed_suite
from runtime.evaluation_config import configure_evaluation

ROOT = Path(__file__).resolve().parents[1]
RUNS = "hinge:1,hinge:2,hinge:3,entropic:1,entropic:2,entropic:3"
# B300: 2 sockets x 45 cores; CPUs 2k and 2k+1 are the two threads of core k.
CORES = [[2 * core, 2 * core + 1] for pair in zip(range(45), range(45, 90)) for core in pair]
GPUS = {gpu: {"name": "B300", "total_gib": 268.0, "free_gib": 268.0} for gpu in range(8)}


def plan(tmp_path, *extra, config=ROOT / "configs" / "ac2.yaml", inventory=GPUS):
    args = run_seed_suite.parser().parse_args(
        ["--config", str(config), "--runs", RUNS, "--workers", "84",
         "--suite-dir", str(tmp_path / "suite"), *extra])
    return run_seed_suite.build_plan(args, allowed_cpus=range(180), core_groups=CORES,
                                     available_ram_gib=2771.0, inventory=inventory)


def test_six_runs_share_84_whole_core_workers(tmp_path):
    result = plan(tmp_path)
    jobs, evaluator = result["jobs"], result["evaluator"]
    assert list(jobs) == ["hinge-s1", "hinge-s2", "hinge-s3", "entropic-s1", "entropic-s2", "entropic-s3"]
    assert [job["gpu_ids"] for job in jobs.values()] == [[0], [1], [2], [3], [4], [5]]
    model = [cpu for job in jobs.values() for cpu in job["cpu_ids"]]
    # One whole core per run, 84 whole cores for evaluation: all 90 cores, none shared.
    assert all([cpus[0] // 2] == [cpus[1] // 2] and len(cpus) == 2
               for cpus in (job["cpu_ids"] for job in jobs.values()))
    assert evaluator["workers"] == 84 and evaluator["mode"] == "pairs"
    assert sorted(model + evaluator["cpu_ids"]) == list(range(180))
    assert all(first // 2 == second // 2 for first, second in cpu_pairs(evaluator["cpu_ids"], 84))
    assert evaluator["command"][-2:] == ["--workers", "84"]
    for name, job in jobs.items():
        mode, seed = name.split("-s")
        command, environment = job["command"], job["environment"]
        assert command[command.index("--advantage-mode") + 1] == mode
        assert command[command.index("--seed") + 1] == seed == environment["TRIOUT"]
        assert command[command.index("--eval-cpus") + 1] == "1"
        assert command[command.index("--shared-eval-socket") + 1] == evaluator["socket"]
        assert environment["CUDA_VISIBLE_DEVICES"] == str(job["gpu_ids"][0])
    # Only the mode and the seed differ between two runs' commands.
    first, last = jobs["hinge-s1"]["command"], jobs["entropic-s3"]["command"]
    assert [a for a, b in zip(first, last) if a != b] == ["hinge", "1"]
    for key in ("TMPDIR", "TTT_FAST_RUNTIME_DIR", "TTT_SUITE_RUN_FILE", "XDG_CACHE_HOME"):
        assert len({job["environment"][key] for job in jobs.values()}) == 6


def test_plan_rejects_what_it_cannot_place(tmp_path):
    with pytest.raises(ValueError, match="whole two-thread cores"):
        plan(tmp_path, "--workers", "85")
    with pytest.raises(ValueError, match="one GPU per run"):
        plan(tmp_path, "--gpus", "0,1")
    busy = {**GPUS, 3: {"name": "B300", "total_gib": 268.0, "free_gib": 100.0}}
    with pytest.raises(ValueError, match=r"in use: \[3\]"):
        plan(tmp_path, inventory=busy)
    for runs in ("hinge:1,hinge:1", "hinge:0", "ppo:1", "hinge"):
        with pytest.raises(ValueError, match="--runs"):
            run_seed_suite.parse_runs(runs)


def test_one_cpu_is_opt_in_for_shared_runs():
    for requested, expected in ((1, 1), (None, 2), (2, 2)):
        merged = {"problem": "ac2", "problem_type": "ac2", "eval_cpus": 1}
        args = SimpleNamespace(evaluation_backend="shared", shared_eval_socket="/tmp/x.sock",
                               eval_cpus=requested, finish_pending_step=False)
        configure_evaluation(merged, {}, {}, args, None)
        assert merged["eval_cpus"] == expected and merged["evaluation_backend"] == "shared"


def payload(problem="ac2", eval_cpus=1):
    return {"config": {"problem": problem, "problem_type": problem, "eval_cpus": eval_cpus,
                       "budget_s": 2, "sandbox_timeout_s": 10},
            "text": "x", "parent": {}}


def test_pair_queue_takes_one_cpu_candidates_but_not_one_cpu_ahc(tmp_path):
    queue = SharedQueue(tmp_path / "pairs", [(0, 1)], launch=lambda row, pair: None, start_dispatch=False)
    try:
        queue.submit("run", "a", payload())
        queue.submit("run", "b", payload(eval_cpus=2))
        with pytest.raises(ValueError, match="one 2-CPU worker"):
            queue.submit("run", "c", {**payload("ahc039"), "config": {
                **payload("ahc039")["config"], "eval_python": "python3"}})
        with pytest.raises(ValueError, match=r"eval_cpus in \(1, 2\)"):
            queue.submit("run", "d", payload(eval_cpus=3))
    finally:
        queue.close()


@pytest.mark.parametrize("eval_cpus, expected", [(1, {18}), (2, {18, 19})])
def test_one_cpu_candidate_is_pinned_to_one_thread_of_its_core(monkeypatch, eval_cpus, expected):
    pinned = []
    monkeypatch.setattr(os, "sched_setaffinity", lambda pid, cpus: pinned.append(set(cpus)), raising=False)
    monkeypatch.setattr(os, "sched_getaffinity", lambda pid: pinned[-1], raising=False)

    class Problem:
        def compute_reward(self, *args, **kwargs):
            from problems.base import RewardResult
            return RewardResult()

    import problems.registry
    monkeypatch.setattr(problems.registry, "get_problem", lambda name, cfg: Problem())
    execute_payload(payload(eval_cpus=eval_cpus), [18, 19])
    assert pinned == [expected] and os.environ["OMP_NUM_THREADS"] == str(eval_cpus)


def test_ac2_prompt_file_comes_from_the_yaml():
    from problems.base import ParentContext
    from problems.registry import get_problem

    config = yaml.safe_load((ROOT / "configs" / "ac2.yaml").read_text())
    assert config["ac2_prompt"] == "ac2-orig-ablation"
    parent = ParentContext(code="def construct_function(): return [1.0]", raw_score=0.9,
                           previous_raw_score=0.8, construction=[1.0])
    ablation = get_problem("ac2", config).build_prompt(parent)[0]["content"]
    default = get_problem("ac2", {key: value for key, value in config.items() if key != "ac2_prompt"})
    # The stated limits follow this launch; the rest is the upstream text.
    assert f"will have {config['budget_s']} seconds to run" in ablation
    assert f"If after {config['budget_s']} seconds" in ablation and "1000 seconds" not in ablation
    assert f"up to {config['eval_cpus']} CPUs" in ablation
    assert "coarse-to-fine optimization" in ablation and "Dinkelbach" not in ablation
    assert "Dinkelbach" in default.build_prompt(parent)[0]["content"]
