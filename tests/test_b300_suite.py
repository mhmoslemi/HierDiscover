"""Deployment planning must not duplicate task configs or share runtime state."""

import json
import os
from pathlib import Path
import socket
import uuid

import pytest
import yaml

from runtime import run_b300_suite as suite


def plan_for(tmp_path, monkeypatch, *arguments):
    paths = {}
    for task in suite.TASK_GPUS:
        path = tmp_path / f"{task}.yaml"
        path.write_text((suite.ROOT / "configs" / f"{task}.yaml").read_text())
        paths[task] = path
    args = suite.parser().parse_args([
        "--suite-dir", str(tmp_path / "output"),
        "--runtime-root", str(tmp_path / "fast"),
        *(argument for task, path in paths.items() for argument in (f"--{task}-config", str(path))),
        *arguments,
    ])
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    inputs = dict(allowed_cpus=list(range(256)),
                  core_groups=[[index, index + 128] for index in range(128)],
                  available_ram_gib=2048,
                  inventory={index: {"name": "B300", "total_gib": 288, "free_gib": 288}
                             for index in range(8)}, suite_id="test-suite")
    return args, paths, inputs


def test_default_mapping_and_whole_core_isolation(tmp_path, monkeypatch):
    args, _, inputs = plan_for(tmp_path, monkeypatch)
    plan = suite.build_plan(args, **inputs)
    assert [job["gpu_ids"] for job in plan["jobs"].values()] == [[0, 1], [2, 3], [4, 5]]
    assert plan["evaluator"]["workers"] == 75
    assert len(set(plan["evaluator"]["cpu_ids"])) == 150
    assigned = set(plan["evaluator"]["cpu_ids"])
    runtime_paths = set()
    for job in plan["jobs"].values():
        assert len(job["cpu_ids"]) == 12
        assert not assigned.intersection(job["cpu_ids"])
        assigned.update(job["cpu_ids"])
        assert all((cpu + 128 if cpu < 128 else cpu - 128) in job["cpu_ids"]
                   for cpu in job["cpu_ids"])
        runtime_paths.add(job["environment"]["TMPDIR"])
        assert "--shared-eval-socket" in job["command"]
        assert "--sandbox-timeout-s" not in job["command"]
        assert "--group-size" not in job["command"]
        assert "--advantage-mode" not in job["command"]
    assert len(runtime_paths) == 3
    assert not Path(plan["directory"]).exists()


def test_latest_yaml_is_read_on_each_plan_without_overrides(tmp_path, monkeypatch):
    args, paths, inputs = plan_for(tmp_path, monkeypatch)
    first = suite.build_plan(args, **inputs)
    config = yaml.safe_load(paths["ac2"].read_text())
    config.update(sandbox_timeout_s=1777, budget_s=1666, learning_rate=0.000123, group_size=7)
    paths["ac2"].write_text(yaml.safe_dump(config))
    second = suite.build_plan(args, **inputs)
    assert second["jobs"]["ac2"]["sandbox_timeout_s"] == 1777
    assert second["jobs"]["ac2"]["budget_s"] == 1666
    assert second["jobs"]["ac2"]["config_sha256"] != first["jobs"]["ac2"]["config_sha256"]
    command = second["jobs"]["ac2"]["command"]
    assert command[command.index("--config") + 1] == str(paths["ac2"])
    assert "--lr" not in command and "--group-size" not in command


def test_vllm_socket_paths_fit_with_real_suite_names_and_long_runtime_roots(tmp_path, monkeypatch):
    args, _, inputs = plan_for(tmp_path, monkeypatch)
    inputs["suite_id"] = "b300-suite-20261214-112727-aa659cad"
    socket_name = str(uuid.UUID(int=0))
    # Reproduce the exact Hadamard path that failed on B300.
    old_path = Path("/dev/shm/ttt-b300-suites") / inputs["suite_id"] / "hadamard/tmp" / socket_name
    assert len(os.fsencode(old_path)) == 110
    temp_paths = set()
    for root in ("/dev/shm/ttt-b300-suites", str(tmp_path / ("long-runtime-root-" * 12))):
        args.runtime_root = root
        plan = suite.build_plan(args, **inputs)
        for job in plan["jobs"].values():
            temporary = Path(job["environment"]["TMPDIR"])
            assert len(os.fsencode(temporary / socket_name)) < 100
            temp_paths.add(temporary)
    assert len(temp_paths) == 3  # Stable per suite/task, independent of cache location.
    inputs["suite_id"] = "b300-suite-20261214-112728-another"
    other = suite.build_plan(args, **inputs)
    assert temp_paths.isdisjoint(Path(job["environment"]["TMPDIR"]) for job in other["jobs"].values())


def test_generated_tmpdir_allows_an_actual_unix_socket(tmp_path, monkeypatch):
    monkeypatch.setattr(suite.os, "access", lambda *_: False)
    settings = suite._runtime_environment(
        "hadamard", [4, 5], [0, 1], "b300-suite-20261214-112727-aa659cad",
        tmp_path / ("long-cache-root-" * 12), tmp_path,
        {"activation_offload_per_run_gib": 128})
    temporary = Path(settings["TMPDIR"])
    temporary.mkdir(exist_ok=False)
    socket_path = temporary / str(uuid.uuid4())
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as endpoint:
            endpoint.bind(str(socket_path))
            endpoint.listen(1)
        assert socket_path.exists()
    finally:
        socket_path.unlink(missing_ok=True)
        temporary.rmdir()


def test_single_task_and_resume_remain_independent(tmp_path, monkeypatch):
    resume = tmp_path / "existing"
    resume.mkdir()
    (resume / "config.json").write_text(json.dumps({"problem": "ac2"}))
    args, _, inputs = plan_for(tmp_path, monkeypatch, "--tasks", "ac2", "--ac2-resume", str(resume))
    plan = suite.build_plan(args, **inputs)
    assert set(plan["jobs"]) == {"ac2"}
    command = plan["jobs"]["ac2"]["command"]
    assert command[-2:] == ["--resume", str(resume)]
    assert plan["jobs"]["ac2"]["gpu_ids"] == [2, 3]


def test_inherited_supervisor_settings_cannot_override_new_launch(monkeypatch):
    monkeypatch.setenv("TTT_SUPERVISOR_CONFIG_SNAPSHOT", "/stale/launch.yaml")
    monkeypatch.setenv("TTT_SUPERVISOR_CONTINUE_STEP", "1")
    monkeypatch.setenv("TTT_LOCAL_EVAL_CPU_IDS", "999")
    monkeypatch.setenv("TTT_TRAINING_GPU_IDS", "7")
    result = suite._job_environment({"AVAILABLE_GPUS": "0,1"})
    assert not any(key.startswith("TTT_SUPERVISOR_") for key in result)
    assert "TTT_LOCAL_EVAL_CPU_IDS" not in result
    assert "TTT_TRAINING_GPU_IDS" not in result
    assert result["AVAILABLE_GPUS"] == "0,1"


def test_overlapping_gpu_inventory_is_rejected(tmp_path, monkeypatch):
    args, _, inputs = plan_for(tmp_path, monkeypatch, "--ac2-gpus", "1,2")
    with pytest.raises(ValueError, match="overlap"):
        suite.build_plan(args, **inputs)


def test_busy_gpu_is_rejected_before_process_creation(tmp_path, monkeypatch):
    args, _, inputs = plan_for(tmp_path, monkeypatch)
    inputs["inventory"][4]["free_gib"] = 100
    with pytest.raises(ValueError, match="already have"):
        suite.build_plan(args, **inputs)


def test_cpu_capacity_is_never_oversubscribed():
    with pytest.raises(ValueError, match="150 distinct"):
        suite.allocate_cpus([[index] for index in range(160)], ["ac1", "ac2", "hadamard"], 6, 75)


def test_ram_plan_is_partitioned_not_reused_by_every_job():
    plan = suite.memory_plan(2048, 3, 75, model_reserve=320, eval_reserve=1, host_reserve=128)
    assert 3 * plan["activation_offload_per_run_gib"] + 3 * 320 + 75 + 128 <= 2048
    assert plan["activation_offload_per_run_gib"] >= 64
    with pytest.raises(ValueError, match="does not fit"):
        suite.memory_plan(1024, 3, 75, model_reserve=320, eval_reserve=1, host_reserve=128)
    with pytest.raises(ValueError, match="does not fit"):
        suite.memory_plan(2048, 3, 75, model_reserve=320, eval_reserve=1, host_reserve=128,
                          offload_budget=500)


def test_model_thread_count_uses_cpu_affinity():
    # Check the isolated calculation without importing torch/distributed workers.
    import ast
    source = (Path(__file__).resolve().parents[1] / "training" / "fast_distributed.py").read_text()
    tree = ast.parse(source)
    assignment = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "allowed_cpus"
                              for target in node.targets))
    from types import SimpleNamespace
    fake_os = SimpleNamespace(sched_getaffinity=lambda _: set(range(12)), cpu_count=lambda: 256)
    value = eval(compile(ast.Expression(assignment.value), "thread_count", "eval"), {"os": fake_os, "world_size": 2})
    assert value == 12


def test_dry_run_creates_no_files_or_processes(tmp_path, monkeypatch, capsys):
    args, _, inputs = plan_for(tmp_path, monkeypatch)
    plan = suite.build_plan(args, **inputs)
    monkeypatch.setattr(suite, "build_plan", lambda args: plan)
    monkeypatch.setattr(suite, "run_plan", lambda *_: pytest.fail("dry-run must not start processes"))
    assert suite.main(["--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out)["evaluator"]["workers"] == 75
    assert not Path(plan["directory"]).exists()


def test_retiring_failed_job_cancels_only_its_namespace(tmp_path, monkeypatch):
    from evaluation import shared_client

    args, _, inputs = plan_for(tmp_path, monkeypatch)
    plan = suite.build_plan(args, **inputs)
    run_dir = tmp_path / "ac1-run"
    (run_dir / "shared_eval").mkdir(parents=True)
    (run_dir / "shared_eval" / "identity.json").write_text(json.dumps({
        "socket": plan["evaluator"]["socket"], "namespace": "ac1-private-attempt"}))
    Path(plan["directory"]).mkdir()
    Path(plan["jobs"]["ac1"]["environment"]["TTT_SUITE_RUN_FILE"]).write_text(str(run_dir))
    requests = []
    monkeypatch.setattr(shared_client, "rpc", lambda endpoint, request: requests.append((endpoint, request)))
    suite._cancel_job(plan, "ac1")
    assert requests == [(plan["evaluator"]["socket"], {"action": "cancel", "namespace": "ac1-private-attempt"})]
    assert plan["jobs"]["ac1"]["evaluations_retired"]
    assert "evaluations_retired" not in plan["jobs"]["ac2"]


def test_failed_job_does_not_stop_other_jobs_and_broker_restarts(tmp_path, monkeypatch):
    from evaluation import shared_client, shared_service

    args, _, inputs = plan_for(tmp_path, monkeypatch, "--tasks", "ac1,ac2")
    plan = suite.build_plan(args, **inputs)
    events = []

    class Process:
        def __init__(self, name, states):
            self.name, self.states, self.pid = name, iter(states), 100 + len(events)
            self.last = None

        def poll(self):
            self.last = next(self.states, self.last)
            return self.last

    processes = iter([
        Process("service1", [None, -9]),
        Process("ac1", [1]),
        Process("ac2", [None, 0]),
        Process("service2", [None, None, None]),
    ])

    def spawn(*_args):
        process = next(processes)
        events.append(("spawn", process.name))
        return process

    def stop(processes):
        events.append(("stop", [process.name for process in processes]))

    monkeypatch.setattr(suite, "_spawn", spawn)
    monkeypatch.setattr(suite, "_stop_processes", stop)
    monkeypatch.setattr(suite.time, "sleep", lambda _: None)
    monkeypatch.setattr(shared_client, "service_status", lambda _: {"workers": 75, "cpu_count": 150})
    monkeypatch.setattr(shared_service, "reap_service_jobs", lambda _: events.append(("reap", True)))
    assert suite.run_plan(plan, 2) == 1
    assert plan["jobs"]["ac1"]["returncode"] == 1
    assert plan["jobs"]["ac2"]["returncode"] == 0
    assert plan["evaluator"]["restarts"] == 1
    assert ("stop", ["ac2"]) not in events
    assert ("spawn", "service2") in events
    assert events[-1] == ("reap", True)
