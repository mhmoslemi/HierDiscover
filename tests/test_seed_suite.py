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


def plan(tmp_path, *extra, workers=("--workers", "168", "--share-cores"),
         config=ROOT / "configs" / "ac2.yaml", inventory=GPUS):
    args = run_seed_suite.parser().parse_args(
        ["--config", str(config), "--runs", RUNS, *workers,
         "--suite-dir", str(tmp_path / "suite"), *extra])
    return run_seed_suite.build_plan(args, allowed_cpus=range(180), core_groups=CORES,
                                     available_ram_gib=2771.0, inventory=inventory)


def test_six_runs_share_168_one_thread_workers(tmp_path):
    result = plan(tmp_path)
    jobs, evaluator = result["jobs"], result["evaluator"]
    assert list(jobs) == ["hinge-s1", "hinge-s2", "hinge-s3", "entropic-s1", "entropic-s2", "entropic-s3"]
    assert [job["gpu_ids"] for job in jobs.values()] == [[0], [1], [2], [3], [4], [5]]
    model = [cpu for job in jobs.values() for cpu in job["cpu_ids"]]
    # One whole core per run; the other 84 cores run one worker per thread.
    assert all([cpus[0] // 2] == [cpus[1] // 2] and len(cpus) == 2
               for cpus in (job["cpu_ids"] for job in jobs.values()))
    assert evaluator["workers"] == 168 and evaluator["mode"] == "pairs"
    assert sorted(model + evaluator["cpu_ids"]) == list(range(180))
    assert len(model) == 12 and sorted(cpu_pairs(evaluator["cpu_ids"], 168, size=1)) == [
        (cpu,) for cpu in range(180) if cpu not in model]
    assert evaluator["command"][-4:] == ["--workers", "168", "--worker-cpus", "1"]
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


def test_whole_core_workers_remain_available(tmp_path):
    evaluator = plan(tmp_path, workers=("--workers", "84"))["evaluator"]
    assert evaluator["workers"] == 84 and evaluator["command"][-1] == "2"
    assert all(first // 2 == second // 2 for first, second in cpu_pairs(evaluator["cpu_ids"], 84))


def test_ac1_b200_single_run_shared_workers(tmp_path, monkeypatch):
    import subprocess
    import sys
    from dataclasses import asdict
    from problems.base import ParentContext
    from problems.registry import get_problem
    from runtime import configuration, gpu_runtime, run_b300_suite

    # Capture the actual shell arguments without launching a service or model.
    capture = tmp_path / "capture"
    capture.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    capture.chmod(0o755)
    monkeypatch.delenv("TTT_CONFIG", raising=False)
    command = subprocess.run(
        ["sh", str(ROOT / "run-commands/ac1/hinge-b200.sh"), "--dry-run"],
        cwd=tmp_path, env={**os.environ, "PYTHON": str(capture)}, check=True,
        capture_output=True, text=True).stdout.splitlines()
    assert command[:2] == ["-m", "runtime.run_b300_suite"]
    args = run_b300_suite.parser().parse_args(command[2:])
    assert args.dry_run
    cores = [[i, i + 112] for pair in zip(range(56), range(56, 112)) for i in pair]
    inventory = {gpu: {"name": "B200", "total_gib": 180, "free_gib": 180} for gpu in (6, 7)}
    plan = run_b300_suite.build_plan(args, allowed_cpus=range(224), core_groups=cores,
                                    inventory=inventory, available_ram_gib=1062.5)
    assert list(plan["jobs"]) == ["ac1"]
    job, service = plan["jobs"]["ac1"], plan["evaluator"]
    assert job["gpu_ids"] == [6, 7] and job["environment"]["CUDA_VISIBLE_DEVICES"] == "6,7"
    assert service["mode"] == "pairs" and service["worker_cpus"] == 1
    assert job["evaluation_workers"] == service["workers"] == 98
    assert service["command"][service["command"].index("--worker-cpus") + 1] == "1"
    assert len(cpu_pairs(service["cpu_ids"], 98, size=1)) == 98
    assert len({cpu % 112 for cpu in service["cpu_ids"]}) == 98
    assert set(service["service_cpu_ids"]) == set(job["cpu_ids"])
    assert len(job["cpu_ids"]) == 12 and set(job["cpu_ids"]).isdisjoint(service["cpu_ids"])
    assert "--coder-model-name" not in job["command"]

    for key in ("AVAILABLE_GPUS", "TTT_LAUNCH_ADVANTAGE_DEFAULT"):
        monkeypatch.setenv(key, job["environment"][key])
    monkeypatch.delenv("TTT_SUPERVISOR_CONFIG_SNAPSHOT", raising=False)
    monkeypatch.setattr(gpu_runtime, "query_gpu_memory", lambda: {})
    monkeypatch.setattr(sys, "argv", job["command"][job["command"].index("--") + 2:])
    cfg, merged = configuration.load_config()
    assert cfg.hardware_profile == "B200_full_ram" and cfg.gpu_ids == "6,7"
    assert cfg.evaluation_backend == "shared" and Path(cfg.shared_eval_socket) == Path(service["socket"]).resolve()
    assert cfg.eval_cpus == 1 and not cfg.evaluation["local"] and cfg.local_eval_workers is None
    problem = get_problem("ac1", merged)
    prompt = problem.build_prompt(ParentContext(**asdict(problem.seed_states()[0])))[0]["content"]
    assert "You can use up to 1 CPU." in prompt

    with pytest.raises(ValueError, match="98 distinct physical cores"):
        run_b300_suite.build_plan(args, allowed_cpus=range(224), core_groups=cores[:103],
                                  inventory=inventory, available_ram_gib=1062.5)


def test_plan_rejects_what_it_cannot_place(tmp_path):
    with pytest.raises(ValueError, match="whole two-thread cores"):
        plan(tmp_path, workers=("--workers", "170", "--share-cores"))
    with pytest.raises(ValueError, match="whole two-thread cores"):
        plan(tmp_path, workers=("--workers", "85"))
    with pytest.raises(ValueError, match="even --workers"):
        plan(tmp_path, workers=("--workers", "167", "--share-cores"))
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


def test_one_thread_workers_take_only_one_cpu_candidates(tmp_path):
    queue = SharedQueue(tmp_path / "threads", cpu_pairs([4, 5, 6, 7], 4, size=1),
                        launch=lambda row, pair: None, start_dispatch=False)
    try:
        assert queue.health()["workers"] == 4 and queue.health()["cpu_count"] == 4
        queue.submit("run", "a", payload())
        with pytest.raises(ValueError, match="one 1-CPU worker"):
            queue.submit("run", "b", payload(eval_cpus=2))
    finally:
        queue.close()
    with pytest.raises(ValueError, match="exactly 4 distinct"):
        cpu_pairs([4, 5, 6], 4, size=1)


def test_client_accepts_one_cpu_on_either_worker_size(monkeypatch, tmp_path):
    from evaluation import shared_client

    def client(problem, eval_cpus, workers, cpu_count):
        monkeypatch.setattr(shared_client, "service_status",
                            lambda path: {"mode": "pairs", "workers": workers, "cpu_count": cpu_count})
        cfg = SimpleNamespace(problem=problem, eval_cpus=eval_cpus, shared_eval_socket="/tmp/x.sock")
        made = shared_client.SharedEvaluator(cfg, tmp_path / f"{problem}-{eval_cpus}-{cpu_count}")
        made.close()

    client("ac2", 1, 168, 168)
    client("ac2", 1, 84, 168)
    client("ac2", 2, 84, 168)
    for problem, eval_cpus, workers, cpu_count in (
            ("ac2", 2, 168, 168), ("ahc039", 1, 84, 168), ("ahc039", 2, 168, 168), ("ac2", 1, 84, 200)):
        with pytest.raises(ValueError, match="two CPUs per worker"):
            client(problem, eval_cpus, workers, cpu_count)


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


def test_ablation_yaml_gives_the_ttt_prompt_and_starting_program():
    import hashlib
    from dataclasses import asdict
    from examples.ac_inequalities.seeds import UPSTREAM_AC2_SEED_PROGRAM
    from problems.base import ParentContext
    from problems.registry import get_problem

    # thetaevolve_initial_program_prev_init at the pinned TTT-Discover commit.
    assert hashlib.sha256(UPSTREAM_AC2_SEED_PROGRAM.encode()).hexdigest() == (
        "c346c1490264d0ae9c155c7a9fc9c630a397859d886afa5004ea54d049c23f71")
    config = yaml.safe_load((ROOT / "configs" / "ac2.yaml").read_text())
    assert config["ac2_prompt"] == "ac2-orig-ablation" and config["ac2_start"] == "ttt"

    problem = get_problem("ac2", config)
    seed = problem.seed_states()[0]
    prompt = problem.build_prompt(ParentContext(**asdict(seed)))[0]["content"]
    # Step 0 as TTT prints it: its program as "the last code we ran", six decimals.
    assert "Here is the last code we ran:\n```python\n" + UPSTREAM_AC2_SEED_PROGRAM + "\n```" in prompt
    assert "\nCurrent lower bound (higher is better): 0.666667\n" in prompt
    assert "starter search program" not in prompt and "Dinkelbach" not in prompt
    assert "coarse-to-fine optimization" in prompt and "will have 1000 seconds to run" in prompt
    child = ParentContext(code="def construct_function(): return [1.0]", raw_score=0.9123456789,
                          previous_raw_score=0.8, construction=[1.0])
    assert "(higher is better): 0.800000 -> 0.912346\n" in problem.build_prompt(child)[0]["content"]

    # ac2_start: fft (or no key) keeps this repository's FFT start and wording.
    for fft in ({**config, "ac2_start": "fft"}, {k: v for k, v in config.items() if k != "ac2_start"}):
        problem = get_problem("ac2", fft)
        prompt = problem.build_prompt(ParentContext(**asdict(problem.seed_states()[0])))[0]["content"]
        assert "starter search program" in prompt and "Dinkelbach" in prompt
        assert UPSTREAM_AC2_SEED_PROGRAM not in prompt
        assert "0.800000000000 -> 0.912345678900" in problem.build_prompt(child)[0]["content"]

    from config_validation import validate_problem_config
    with pytest.raises(ValueError, match="ac2_start must be ttt or fft"):
        validate_problem_config({**config, "ac2_start": "TTT"})
    default = get_problem("ac2", {k: v for k, v in config.items() if k != "ac2_prompt"})
    assert "Dinkelbach" in default.build_prompt(child)[0]["content"]


def test_ac1_start_switches_only_the_seed_program_and_its_label():
    import hashlib
    from dataclasses import asdict
    from examples.ac_inequalities.seeds import upstream_ac1_seed_program
    from problems.base import ParentContext
    from problems.registry import get_problem

    # example_ae_program_random_init(1000) at the pinned TTT-Discover commit.
    program = upstream_ac1_seed_program()
    assert hashlib.sha256(program.encode()).hexdigest() == (
        "e941d029608c6ea86938297a40745bedc497e5b5fce0ca256b0e310704018c14")
    config = yaml.safe_load((ROOT / "configs" / "ac1.yaml").read_text())
    assert config["ac1_start"] == "fft"
    assert (config["budget_s"], config["sandbox_timeout_s"]) == (1100, 1200)
    child = ParentContext(code="def propose_candidate(): return [1.0]", raw_score=1.506357279479,
                          previous_raw_score=1.507364732231, construction=[1.0])
    child_prompts = []
    seeds = []
    for start in ("ttt", "fft", None):
        cfg = {**config, "ac1_ttt_rollouts": True, "ac1_start": start}
        if start is None:
            del cfg["ac1_start"]
        problem = get_problem("ac1", cfg)
        seed = problem.seed_states()[0]
        seeds.append(seed)
        prompt = problem.build_prompt(ParentContext(**asdict(seed)))[0]["content"]
        assert seed.code in prompt
        assert "upper bound (lower is better): 2.000000\nTarget: 1.503. Current gap: 0.497000." in prompt
        assert "will have 1000 seconds to run" in prompt
        if start == "ttt":
            assert "Here is the last code we ran:\n```python\n" + program + "\n```" in prompt
            assert "propose_candidate(seed=42, budget_s=1000, **kwargs)" in prompt
            assert "starter search program" not in prompt
        else:
            assert "starter search program" in prompt and program not in prompt
            assert "minimax_objective" in prompt and "BUDGET_SECONDS = 1000.0" in prompt
        child_prompts.append(problem.build_prompt(child)[0]["content"])
    assert seeds[0].construction == seeds[1].construction == seeds[2].construction
    assert len(set(seeds[0].construction)) == 1
    assert len(set(child_prompts)) == 1
    assert "(lower is better): 1.507365 -> 1.506357" in child_prompts[0]
    assert child.code in child_prompts[0] and "starter search program" not in child_prompts[0]

    from config_validation import validate_problem_config
    validate_problem_config(config)
    with pytest.raises(ValueError, match="ac1_start must be ttt or fft"):
        validate_problem_config({**config, "ac1_start": "FFT"})
    with pytest.raises(ValueError, match="ac1_start is not valid"):
        validate_problem_config({"problem": "ac2", "ac1_start": "fft"}, require_complete=False)


def test_ac1_resume_keeps_saved_starter(monkeypatch, tmp_path):
    import json
    import sys
    from runtime import configuration, gpu_runtime

    monkeypatch.setenv("AVAILABLE_GPUS", "0,1,2,3")
    monkeypatch.delenv("TTT_SUPERVISOR_CONFIG_SNAPSHOT", raising=False)
    monkeypatch.setattr(configuration, "_isolated_evaluation_cpu_ids", lambda: list(range(180)))
    monkeypatch.setattr(configuration, "generation_cpu_ids", lambda *args, **kwargs: [])
    monkeypatch.setattr(gpu_runtime, "query_gpu_memory", lambda: {})
    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--problem", "ac1"])
    fresh, saved = configuration.load_config()
    assert fresh.ac1_start == "fft" and fresh.ac1_ttt_rollouts

    monkeypatch.setattr(sys, "argv", ["orchestrator.py", "--resume", str(tmp_path)])
    for start in ("fft", "ttt", None):
        if start is None:
            del saved["ac1_start"]  # Runs predating ac1_start showed the LP program.
        else:
            saved["ac1_start"] = start
        (tmp_path / "config.json").write_text(json.dumps(saved))
        resumed, _ = configuration.load_config()
        assert resumed.ac1_start == (start or "ttt")
        assert (resumed.rollout_prompt_revision == fresh.rollout_prompt_revision) == (start == "fft")
